"""Geometry-adaptive learned atom-centred quadrature for a frozen exchange-correlation integrand.

The grid is exactly the classical parent rule at initialization.  Bounded monotone radial maps and shell rotations
in smooth covariant atomic frames move the points; AO, Becke, density, gradient and kinetic-density features are
evaluated in Torch, so point motion stays inside the scalar-energy graph.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import os
from typing import Any, Callable, Literal

import numpy as np
import torch
from torch import nn

from model.pbe_operator.shell_topology import (
    _segment_sum,
    _structured_shell_topology,
)
from model.pbe_operator.electronic_precision import (
    NEURAL_DTYPE,
    PHYSICAL_DTYPE,
    module_floating_dtype,
    require_physical_dtype,
    weighted_segment_sum,
)
from model.pbe_operator.local_covariant_frames import (
    local_frame_from_vectors,
)
from model.pbe_operator.covariant_grid import (
    _topology_spectral_weights,
    principal_axis_positions,
    principal_axis_positions_batch,
    topology_spectral_positions,
    topology_spectral_positions_batch,
)
from model.pbe_operator.transport_quadrature import (
    TransportMeasureMode,
    assemble_transport_grid,
    normalize_transport_block_multipliers,
    point_coordinate_partials,
    point_energy_partials,
    spherical_transport_area_jacobian,
)
from model.grids.becke import (
    becke_partition_weights_radius,
    becke_partition_weights_radius_directional,
)


def exact_split_controller_rematerialization_mode() -> str:
    """Return the qualified controller mixed-derivative implementation.

    Reverse-over-reverse is the production authority.  The forward mixed-JVP
    remains available only as an explicit diagnostic: one-step agreement was
    insufficient to prevent trajectory-level drift in cold-start training.
    """

    mode = os.environ.get("NAO_EXACT_SPLIT_REMATERIALIZE_MODE", "reverse")
    if mode not in {"forward", "reverse"}:
        raise ValueError(
            "NAO_EXACT_SPLIT_REMATERIALIZE_MODE must be forward or reverse"
        )
    return mode

__all__ = [
    "AtomicGridMeasureMode",
    "ClassicalGridTemplate",
    "DetachedGeometryResidualResponseController",
    "DetachedXCMeasureResponseController",
    "DifferentiableGeometryAdaptiveXCFunctional",
    "FixedGridResponseController",
    "exact_split_controller_rematerialization_mode",
    "GeometryAdaptiveGridConfig",
    "GeometryAdaptiveGridController",
    "GeometryDiffeomorphicTransportConfig",
    "GeometryDiffeomorphicTransportController",
    "PrincipalAxisBodyFrameController",
    "TopologySpectralBodyFrameController",
    "LearnedMomentBodyFrameController",
    "PreparedGridBatch",
    "smooth_covariant_atomic_frames",
]

AtomicGridMeasureMode = Literal["reference", "pushforward"]


@dataclass(frozen=True)
class PreparedGridBatch:
    """Density-independent sparse-grid state reused across an SCF trajectory.

    Geometry transport, Becke weights, AO values, and AO derivatives are
    invariant while only the density changes.  Caching them once removes the
    largest duplicated part of every fixed-geometry Fock build.
    """

    ao: torch.Tensor
    ao_gradient: torch.Tensor
    coordinates: torch.Tensor
    grid_weights: torch.Tensor
    atomic_grid_weights: torch.Tensor
    atomic_grid_sizes: torch.Tensor
    positions: torch.Tensor
    point_counts: tuple[int, ...]
    geometry_residual_energy: torch.Tensor | None = None
    # Compact large-system execution may retain AO fields only in spatial
    # tiles.  This optional plan is deliberately an opaque execution detail:
    # the physical PreparedGridBatch contract remains unchanged, while
    # density/Fock adjoints can avoid a global [points, AO] materialization.
    local_grid: Any | None = None
    # Optional support-space AO field collocated directly from the compact
    # source blocks.  When present this is an exact alternative view of the
    # same AO boundary, not a second learned approximation.  Keeping it
    # separate from ``local_grid`` lets the final conservative force retain
    # the parent topology while repeated compact-SCF contractions never form
    # a parent-AO field followed by ``Phi @ B``.
    direct_support_grid: Any | None = None
    # Coefficients used to build ``direct_support_grid``.  Consumers use the
    # direct view only when the requested contraction shares this storage;
    # otherwise they fall back to the algebraic parent-grid authority.
    direct_support_coefficients: torch.Tensor | None = None
    # Optional immutable periodic-image topology for the procedural primary-
    # AO value/gradient VJP.  It contains only integer masks and lattice
    # translations; ordinary callers can ignore it.  Keeping this beside the
    # prepared boundary prevents the force path from rebuilding or guessing
    # the image topology selected by compact AO preparation.
    native_ao_vjp_images: Any | None = None

    def __post_init__(self) -> None:
        if self.ao.dtype not in {NEURAL_DTYPE, PHYSICAL_DTYPE}:
            raise TypeError("cached AO values must be float32 or float64")
        if self.ao_gradient.dtype != self.ao.dtype:
            raise TypeError("cached AO values and derivatives must match")
        require_physical_dtype(
            "prepared sparse-grid physical state",
            self.coordinates,
            self.grid_weights,
            self.atomic_grid_weights,
            self.positions,
        )
        if (
            self.geometry_residual_energy is not None
            and not self.geometry_residual_energy.is_floating_point()
        ):
            raise TypeError("prepared geometry residual must be floating point")


@dataclass(frozen=True)
class GeometryAdaptiveGridConfig:
    """Bounded Route-A controller configuration."""

    hidden_channels: int = 48
    radial_channels: int = 16
    interaction_layers: int = 2
    cutoff_bohr: float = 9.45
    maximum_log_increment: float = math.log(1.05)
    maximum_rotation_radians: float = math.radians(5.0)
    maximum_log_weight: float = math.log(2.0)
    # The LDA part evaluates rho^(4/3) after clipping rho at zero.
    # PyTorch's mixed density/coordinate derivative then encounters
    # rho^(-2/3) at exact far-grid underflow zeros.  This negligible floor
    # preserves energies and operators at reported precision while keeping
    # Route-A Fock/force backpropagation finite.
    density_derivative_floor: float = 1.0e-18
    enable_rotation: bool = False
    enable_weight_residual: bool = False
    elements: tuple[int, ...] = (1, 6, 7, 8, 9)

    def __post_init__(self) -> None:
        if self.hidden_channels < 1 or self.radial_channels < 2:
            raise ValueError("Route-A channel counts must be positive")
        if self.interaction_layers not in {1, 2}:
            raise ValueError("Route A supports one or two interactions")
        if self.cutoff_bohr <= 0.0:
            raise ValueError("Route-A cutoff must be positive")
        if not 0.0 < self.maximum_log_increment <= math.log(1.25):
            raise ValueError("radial increment bound must lie in (0, log(1.25)]")
        if not 0.0 <= self.maximum_rotation_radians <= math.pi:
            raise ValueError("rotation bound must lie in [0, pi]")
        if self.maximum_log_weight <= 0.0:
            raise ValueError("weight bound must be positive")
        if self.density_derivative_floor <= 0.0:
            raise ValueError("density derivative floor must be positive")


@dataclass(frozen=True)
class GeometryDiffeomorphicTransportConfig:
    """Geometry-conditioned monotone radial and spherical transport."""

    hidden_channels: int = 48
    radial_channels: int = 16
    interaction_layers: int = 2
    cutoff_bohr: float = 9.45
    maximum_log_increment: float = math.log(1.05)
    angular_degree: int = 2
    maximum_angular_displacement: float = math.radians(3.0)
    density_derivative_floor: float = 1.0e-18
    enable_angular_transport: bool = True
    elements: tuple[int, ...] = (1, 6, 7, 8, 9)

    def __post_init__(self) -> None:
        if self.hidden_channels < 1 or self.radial_channels < 2:
            raise ValueError("transport channel counts must be positive")
        if self.interaction_layers not in {1, 2}:
            raise ValueError("transport supports one or two interactions")
        if not 0.0 < self.maximum_log_increment <= math.log(1.25):
            raise ValueError("invalid monotone radial increment bound")
        if self.angular_degree not in {1, 2, 3}:
            raise ValueError("spherical transport supports L=1,2,3")
        if not 0.0 < self.maximum_angular_displacement < math.pi:
            raise ValueError("invalid angular displacement bound")
        if self.density_derivative_floor <= 0:
            raise ValueError("density derivative floor must be positive")


def _element_indices(atomic_numbers: torch.Tensor, elements: tuple[int, ...]) -> torch.Tensor:
    supported = torch.as_tensor(
        elements,
        dtype=atomic_numbers.dtype,
        device=atomic_numbers.device,
    )
    matches = atomic_numbers[:, None] == supported[None]
    if not bool(matches.any(dim=-1).all()):
        missing = sorted(set(atomic_numbers.detach().cpu().tolist()) - set(elements))
        raise ValueError(f"unsupported adaptive-grid elements: {missing}")
    return matches.to(torch.long).argmax(dim=-1)


def _skew_batch(vector: torch.Tensor) -> torch.Tensor:
    """Return batched cross-product matrices for vectors shaped ``[...,3]``."""

    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )


def smooth_covariant_atomic_frames(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    *,
    cutoff_bohr: float = 9.45,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct smooth local frames and a degeneracy confidence per atom.

    The two frame vectors are different smooth radial/element moments of bond
    directions.  No laboratory axis enters the construction.  Consequently a
    joint proper rotation of the geometry left-multiplies every returned
    frame.  Near-collinear environments receive small confidence and therefore
    suppress Route-A angular motion.
    """

    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [atoms,3]")
    if atomic_numbers.shape != (positions.shape[0],):
        raise ValueError("atomic numbers do not match positions")
    atoms = positions.shape[0]
    if atoms < 2:
        identity = torch.eye(3, dtype=positions.dtype, device=positions.device).unsqueeze(0)
        return identity, positions.new_zeros(1)
    displacement = positions[None, :, :] - positions[:, None, :]
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    mask = ~torch.eye(atoms, dtype=torch.bool, device=positions.device)
    direction = displacement / distance.clamp_min(1e-12).unsqueeze(-1)
    neighbor_z = atomic_numbers.to(positions.dtype)[None, :]
    scaled = distance / cutoff_bohr
    first_weight = torch.exp(-scaled) * (1.0 + 0.025 * neighbor_z) * mask.to(positions.dtype)
    second_weight = (
        torch.exp(-2.0 * scaled)
        * (1.0 + 0.0025 * neighbor_z.square())
        * (0.5 + scaled)
        * mask.to(positions.dtype)
    )
    primary = torch.einsum("ab,abx->ax", first_weight, direction)
    secondary = torch.einsum("ab,abx->ax", second_weight, direction)
    frames = []
    confidence = []
    for atom in range(atoms):
        frame = local_frame_from_vectors(primary[atom], secondary[atom])
        frames.append(frame.rotation)
        confidence.append(frame.confidence)
    return torch.stack(frames), torch.stack(confidence)


class _InvariantGeometryEncoder(nn.Module):
    """Small distance-message encoder shared by Routes A and B."""

    def __init__(
        self,
        *,
        channels: int,
        radial_channels: int,
        layers: int,
        cutoff_bohr: float,
        elements: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.radial_channels = int(radial_channels)
        self.layers = int(layers)
        self.cutoff_bohr = float(cutoff_bohr)
        self.elements = tuple(elements)
        self.embedding = nn.Embedding(len(elements), channels)
        self.messages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * channels + radial_channels, channels),
                    nn.SiLU(),
                    nn.Linear(channels, channels),
                )
                for _ in range(layers)
            ]
        )
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * channels, channels),
                    nn.SiLU(),
                    nn.Linear(channels, channels),
                )
                for _ in range(layers)
            ]
        )
        self.float()

    def forward(self, positions: torch.Tensor, atomic_numbers: torch.Tensor) -> torch.Tensor:
        neural_dtype = module_floating_dtype(self)
        positions = positions.to(dtype=neural_dtype)
        indices = _element_indices(atomic_numbers, self.elements)
        state = self.embedding(indices)
        atoms = positions.shape[0]
        source, target = torch.where(~torch.eye(atoms, dtype=torch.bool, device=positions.device))
        displacement = positions[source] - positions[target]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        keep = distance < self.cutoff_bohr
        source = source[keep]
        target = target[keep]
        distance = distance[keep]
        frequency = torch.arange(
            1,
            self.radial_channels + 1,
            dtype=positions.dtype,
            device=positions.device,
        )
        scaled = distance[:, None] / self.cutoff_bohr
        cutoff = 0.5 * (torch.cos(math.pi * scaled) + 1.0)
        radial = torch.sin(math.pi * frequency[None] * scaled) * cutoff
        for message, update in zip(self.messages, self.updates, strict=True):
            edge = message(torch.cat((state[source], state[target], radial), dim=-1))
            aggregate = state.new_zeros(state.shape)
            aggregate.index_add_(0, target, edge)
            state = state + update(torch.cat((state, aggregate), dim=-1))
        return state


class ClassicalGridTemplate(nn.Module):
    """Fixed atom-grid topology and AO basis for one composition/basis."""

    def __init__(
        self,
        molecule: Any,
        rule: Any,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        from model.pbe_operator.classical_grid_rules import (
            build_classical_grid,
        )
        from model.grids.ao import extract_basis
        from model.grids.atom_grid import bragg_a_matrix

        device = torch.device(device)
        grid = build_classical_grid(molecule, rule, partition=False)       # atomic grids only
        atomic = grid.gen_atomic_grids(
            molecule,
            atom_grid=grid.atom_grid,
            radi_method=grid.radi_method,
            level=grid.level,
            prune=grid.prune,
        )
        offsets: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        parents: list[np.ndarray] = []
        sizes: list[int] = []
        shell_ids: list[np.ndarray] = []
        shell_offset = 0
        block_atoms: list[int] = []
        block_shells: list[int] = []
        block_sizes: list[int] = []
        for atom in range(molecule.natm):
            coordinates, volume = atomic[molecule.atom_symbol(atom)]
            coordinates = np.asarray(coordinates, dtype=np.float64)
            volume = np.asarray(volume, dtype=np.float64)
            radii = np.linalg.norm(coordinates, axis=-1)
            # Cluster shells at relative rather than absolute precision.  An
            # absolute 1e-13 rounding threshold merges the innermost nodes of
            # otherwise valid high-rank Treutler--Ahlrichs rules (for example
            # 40 and 50 radial shells), while the norm of directions on one
            # physical shell differs only at floating-point relative error.
            if np.any(radii <= 0.0):
                raise ValueError("atomic radial grid contains a nonpositive radius")
            rounded = np.round(np.log(radii), decimals=12)
            unique = np.unique(rounded)
            local_shell = np.searchsorted(unique, rounded)
            offsets.append(coordinates)
            weights.append(volume)
            parents.append(np.full(len(volume), atom, dtype=np.int64))
            sizes.append(len(volume))
            shell_ids.append(local_shell + shell_offset)
            for shell in range(len(unique)):
                block_atoms.append(atom)
                block_shells.append(shell)
                block_sizes.append(int(np.sum(local_shell == shell)))
            shell_offset += len(unique)
        numbers = np.asarray(molecule.atom_charges(), dtype=np.int64)
        self.register_buffer(
            "offsets",
            torch.as_tensor(np.vstack(offsets), dtype=dtype, device=device),
        )
        self.register_buffer(
            "raw_weights",
            torch.as_tensor(np.hstack(weights), dtype=dtype, device=device),
        )
        self.register_buffer(
            "parent_atoms",
            torch.as_tensor(np.hstack(parents), dtype=torch.long, device=device),
        )
        self.register_buffer(
            "atomic_grid_sizes",
            torch.as_tensor(sizes, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "point_blocks",
            torch.as_tensor(np.hstack(shell_ids), dtype=torch.long, device=device),
        )
        self.register_buffer(
            "block_atoms",
            torch.as_tensor(block_atoms, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "block_shells",
            torch.as_tensor(block_shells, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "block_sizes",
            torch.as_tensor(block_sizes, dtype=dtype, device=device),
        )
        self.register_buffer(
            "atomic_numbers",
            torch.as_tensor(numbers, dtype=torch.long, device=device),
        )
        maximum_shell = _segment_sum(
            torch.ones(len(block_atoms), dtype=dtype, device=device),
            self.block_atoms,
            molecule.natm,
        )
        self.register_buffer(
            "block_shell_fraction",
            self.block_shells.to(dtype) / (maximum_shell[self.block_atoms] - 1.0).clamp_min(1.0),
        )
        self.register_buffer(
            "a_matrix",
            bragg_a_matrix(numbers, dtype=dtype, device=device),
        )
        self.basis = extract_basis(molecule, dtype=dtype, device=device)
        self.rule_payload = rule.payload()
        self.rule_hash = rule.rule_hash()
        drops = getattr(rule, "inner_shell_drop_counts", None)
        # (H, C, O) counts; N takes C's and F O's (the QM9 K chart's inner drop)
        by_symbol = {} if drops is None else {"H": int(drops[0]), "C": int(drops[1]), "N": int(drops[1]),
                                              "O": int(drops[2]), "F": int(drops[2])}
        self.inner_shell_drop_by_number = {
            int(numbers[atom]): by_symbol.get(molecule.atom_pure_symbol(atom), 0) for atom in range(molecule.natm)}
        self.maximum_atom_grid_size = max(sizes)

    @property
    def points(self) -> int:
        return int(self.offsets.shape[0])


class GeometryAdaptiveGridController(nn.Module):
    """Bounded monotone radial map plus covariant complete-shell rotations."""

    def __init__(
        self,
        config: GeometryAdaptiveGridConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or GeometryAdaptiveGridConfig()
        self.encoder = _InvariantGeometryEncoder(
            channels=self.config.hidden_channels,
            radial_channels=self.config.radial_channels,
            layers=self.config.interaction_layers,
            cutoff_bohr=self.config.cutoff_bohr,
            elements=self.config.elements,
        )
        self.shell_head = nn.Sequential(
            nn.Linear(self.config.hidden_channels + 3, self.config.hidden_channels),
            nn.SiLU(),
            nn.Linear(self.config.hidden_channels, 5),
        ).float()
        nn.init.zeros_(self.shell_head[-1].weight)
        nn.init.zeros_(self.shell_head[-1].bias)

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        *,
        parent_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if positions.shape != (len(template.atomic_numbers), 3):
            raise ValueError("Route-A positions have the wrong shape")
        if template.atomic_numbers.device != positions.device:
            raise ValueError("template buffers and positions differ in device")
        offsets = template.offsets if parent_offsets is None else parent_offsets
        if offsets.shape != template.offsets.shape:
            raise ValueError("parent offsets have the wrong shape")
        atom_state = self.encoder(positions, template.atomic_numbers)
        fraction = template.block_shell_fraction.to(dtype=atom_state.dtype)
        shell_features = torch.cat(
            (
                atom_state[template.block_atoms],
                fraction[:, None],
                fraction.square()[:, None],
                torch.log1p(template.block_sizes.to(dtype=atom_state.dtype))[:, None],
            ),
            dim=-1,
        )
        # Cross the neural/physical boundary before any deformation,
        # Jacobian, Becke, or quadrature algebra.
        raw = self.shell_head(shell_features).to(dtype=offsets.dtype)
        increment_factor = torch.exp(self.config.maximum_log_increment * torch.tanh(raw[:, 0]))
        block_radius = _segment_sum(
            torch.linalg.vector_norm(offsets, dim=-1),
            template.point_blocks,
            len(template.block_atoms),
        ) / template.block_sizes.clamp_min(1.0)
        new_block_radius = torch.empty_like(block_radius)
        increment_ratio = torch.empty_like(block_radius)
        for atom in range(len(template.atomic_numbers)):
            indices = torch.nonzero(template.block_atoms == atom).flatten()
            radius = block_radius[indices]
            increments = torch.cat((radius[:1], radius[1:] - radius[:-1]))
            new_increments = increments * increment_factor[indices]
            new_block_radius[indices] = torch.cumsum(new_increments, dim=0)
            increment_ratio[indices] = new_increments / increments.clamp_min(1e-14)
        radius_ratio = new_block_radius / block_radius.clamp_min(1e-14)
        radial_jacobian = radius_ratio.square() * increment_ratio
        direction = offsets / torch.linalg.vector_norm(offsets, dim=-1).clamp_min(1e-14).unsqueeze(
            -1
        )
        if self.config.enable_rotation:
            frames, confidence = smooth_covariant_atomic_frames(
                positions,
                template.atomic_numbers,
                cutoff_bohr=self.config.cutoff_bohr,
            )
            local_angle = (
                self.config.maximum_rotation_radians
                * torch.tanh(raw[:, 1:4])
                * confidence[template.block_atoms, None]
            )
            lab_angle = torch.einsum(
                "bij,bj->bi",
                frames[template.block_atoms],
                local_angle,
            )
            rotation = torch.matrix_exp(_skew_batch(lab_angle))
            direction = torch.einsum(
                "pij,pj->pi",
                rotation[template.point_blocks],
                direction,
            )
        else:
            confidence = positions.new_ones(len(template.atomic_numbers))
            lab_angle = positions.new_zeros((len(template.block_atoms), 3))
        moved_offsets = direction * new_block_radius[template.point_blocks, None]
        coordinates = positions[template.parent_atoms] + moved_offsets
        raw_weights = template.raw_weights * radial_jacobian[template.point_blocks]
        if self.config.enable_weight_residual:
            log_residual = self.config.maximum_log_weight * torch.tanh(raw[:, 4])
            residual = torch.exp(log_residual)
            block_mass = _segment_sum(
                raw_weights,
                template.point_blocks,
                len(template.block_atoms),
            )
            original_atom_mass = _segment_sum(
                block_mass,
                template.block_atoms,
                len(template.atomic_numbers),
            )
            modulated_atom_mass = _segment_sum(
                block_mass * residual,
                template.block_atoms,
                len(template.atomic_numbers),
            )
            normalized_residual = residual * (
                original_atom_mass[template.block_atoms]
                / modulated_atom_mass[template.block_atoms].clamp_min(1e-30)
            )
            raw_weights = raw_weights * normalized_residual[template.point_blocks]
            atomic_measure_multiplier = normalized_residual[template.point_blocks]
        else:
            log_residual = raw[:, 4] * 0.0
            atomic_measure_multiplier = torch.ones_like(template.raw_weights)
        return (
            coordinates,
            raw_weights,
            {
                "atomic_measure_multiplier": atomic_measure_multiplier,
                "block_radius": new_block_radius,
                "radius_ratio": radius_ratio,
                "radial_increment_factor": increment_factor,
                "radial_jacobian": radial_jacobian,
                "maximum_rotation": torch.linalg.vector_norm(lab_angle, dim=-1).max(),
                "minimum_frame_confidence": confidence.min(),
                "maximum_abs_log_weight": log_residual.abs().max(),
            },
        )

    def checkpoint(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }


class GeometryDiffeomorphicTransportController(nn.Module):
    """Monotone radial transport plus a bounded spherical tangent flow."""

    def __init__(
        self,
        config: GeometryDiffeomorphicTransportConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or GeometryDiffeomorphicTransportConfig()
        self.encoder = _InvariantGeometryEncoder(
            channels=self.config.hidden_channels,
            radial_channels=self.config.radial_channels,
            layers=self.config.interaction_layers,
            cutoff_bohr=self.config.cutoff_bohr,
            elements=self.config.elements,
        )
        self.angular_modes = sum(
            2 * degree + 1 for degree in range(1, self.config.angular_degree + 1)
        )
        outputs = 1 + (2 * self.angular_modes if self.config.enable_angular_transport else 0)
        self.shell_head = nn.Sequential(
            nn.Linear(
                self.config.hidden_channels + 3,
                self.config.hidden_channels,
            ),
            nn.SiLU(),
            nn.Linear(self.config.hidden_channels, outputs),
        ).float()
        nn.init.zeros_(self.shell_head[-1].weight)
        nn.init.zeros_(self.shell_head[-1].bias)
        self.register_buffer(
            "_shell_feature_sizes_override",
            torch.empty(0, dtype=torch.float64),
            persistent=False,
        )

    def set_shell_feature_sizes_override(self, sizes: torch.Tensor | None) -> None:
        """Freeze parent-rule shell descriptors in angular-order audits."""

        if sizes is None:
            self._shell_feature_sizes_override = self.shell_head[0].weight.new_empty(
                0, dtype=torch.float64
            )
            return
        self._shell_feature_sizes_override = torch.as_tensor(
            sizes,
            dtype=torch.float64,
            device=self.shell_head[0].weight.device,
        )

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        *,
        parent_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        offsets = template.offsets if parent_offsets is None else parent_offsets
        atom_state = self.encoder(positions, template.atomic_numbers)
        fraction = template.block_shell_fraction.to(dtype=atom_state.dtype)
        feature_sizes = (
            self._shell_feature_sizes_override
            if self._shell_feature_sizes_override.numel()
            else template.block_sizes
        )
        if feature_sizes.shape != template.block_sizes.shape:
            raise ValueError("T1 shell-feature size override is incompatible")
        shell_features = torch.cat(
            (
                atom_state[template.block_atoms],
                fraction[:, None],
                fraction.square()[:, None],
                torch.log1p(feature_sizes.to(dtype=atom_state.dtype))[:, None],
            ),
            dim=-1,
        )
        # Cross the neural/physical boundary before applying the transport.
        raw = self.shell_head(shell_features).to(dtype=offsets.dtype)
        increment_factor = torch.exp(self.config.maximum_log_increment * torch.tanh(raw[:, 0]))
        block_radius = _segment_sum(
            torch.linalg.vector_norm(offsets, dim=-1),
            template.point_blocks,
            len(template.block_atoms),
        ) / template.block_sizes.clamp_min(1.0)
        new_block_radius = torch.empty_like(block_radius)
        increment_ratio = torch.empty_like(block_radius)
        for atom in range(len(template.atomic_numbers)):
            indices = torch.nonzero(template.block_atoms == atom).flatten()
            radius = block_radius[indices]
            increments = torch.cat((radius[:1], radius[1:] - radius[:-1]))
            changed = increments * increment_factor[indices]
            new_block_radius[indices] = torch.cumsum(changed, dim=0)
            increment_ratio[indices] = changed / increments.clamp_min(1e-14)
        radius_ratio = new_block_radius / block_radius.clamp_min(1e-14)
        radial_jacobian = radius_ratio.square() * increment_ratio

        direction = offsets / torch.linalg.vector_norm(offsets, dim=-1, keepdim=True).clamp_min(
            1e-14
        )
        angular_jacobian = torch.ones_like(template.raw_weights)
        coefficient = raw[:, :0]
        maximum_displacement = positions.new_zeros(())
        if self.config.enable_angular_transport:
            frames, confidence = smooth_covariant_atomic_frames(
                positions,
                template.atomic_numbers,
                cutoff_bohr=self.config.cutoff_bohr,
            )
            point_frame = frames[template.parent_atoms]
            local_direction = torch.einsum("pji,pj->pi", point_frame, direction)
            normalized_local_direction = local_direction / (
                torch.linalg.vector_norm(local_direction, dim=-1, keepdim=True).clamp_min(1e-14)
            )
            scale = self.config.maximum_angular_displacement / math.sqrt(float(self.angular_modes))
            coefficient = scale * torch.tanh(raw[:, 1:])
            coefficient = coefficient * confidence[template.block_atoms, None]
            gradient, curl = coefficient.split(self.angular_modes, dim=-1)
            mapped_local, angular_jacobian = spherical_transport_area_jacobian(
                local_direction,
                gradient[template.point_blocks],
                curl[template.point_blocks],
                maximum_degree=self.config.angular_degree,
                maximum_displacement=(self.config.maximum_angular_displacement),
            )
            point_confidence = confidence[template.parent_atoms]
            angular_jacobian = 1.0 + point_confidence * (angular_jacobian - 1.0)
            # Apply only the learned local displacement in the lab frame.
            # This preserves the exact identity even when a near-collinear
            # environment gives a rank-deficient low-confidence frame.
            lab_displacement = torch.einsum(
                "pij,pj->pi",
                point_frame,
                mapped_local - normalized_local_direction,
            )
            direction = direction + lab_displacement
            direction = direction / torch.linalg.vector_norm(
                direction, dim=-1, keepdim=True
            ).clamp_min(1e-14)
            cosine = torch.sum(normalized_local_direction * mapped_local, dim=-1)
            maximum_displacement = torch.acos(cosine.clamp(-1.0, 1.0)).max()
        else:
            confidence = positions.new_ones(len(template.atomic_numbers))

        moved_offsets = direction * new_block_radius[template.point_blocks, None]
        coordinates = positions[template.parent_atoms] + moved_offsets
        raw_weights = (
            template.raw_weights * radial_jacobian[template.point_blocks] * angular_jacobian
        )
        return (
            coordinates,
            raw_weights,
            {
                "angular_coefficients": coefficient,
                "angular_jacobian": angular_jacobian,
                "atomic_measure_multiplier": torch.ones_like(template.raw_weights),
                "block_radius": new_block_radius,
                "maximum_angular_displacement": maximum_displacement,
                "maximum_rotation": maximum_displacement,
                "minimum_frame_confidence": confidence.min(),
                "radial_increment_factor": increment_factor,
                "radial_jacobian": radial_jacobian,
                "radius_ratio": radius_ratio,
            },
        )

    def checkpoint(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }


def _spin_density_features(
    p_alpha: torch.Tensor,
    p_beta: torch.Tensor,
    ao: torch.Tensor,
    ao_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    density_matrix = torch.stack((p_alpha, p_beta))
    density_matrix = 0.5 * (density_matrix + density_matrix.transpose(-1, -2))
    c0 = torch.einsum("smn,gn->smg", density_matrix, ao)
    density = torch.einsum("smg,gm->sg", c0, ao)
    gradient = 2.0 * torch.einsum("smg,xgm->sxg", c0, ao_gradient)
    kinetic = density.new_zeros((2, ao.shape[0]))
    for axis in range(3):
        derivative_contraction = torch.einsum("smn,gn->smg", density_matrix, ao_gradient[axis])
        kinetic = kinetic + 0.5 * torch.einsum(
            "smg,gm->sg",
            derivative_contraction,
            ao_gradient[axis],
        )
    return density, gradient, kinetic


def _spin_density_features_batch(
    p_alpha: torch.Tensor,
    p_beta: torch.Tensor,
    ao: torch.Tensor,
    ao_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized spin features for fixed-shape molecular batches."""

    if (
        p_alpha.ndim != 3
        or p_beta.shape != p_alpha.shape
        or ao.ndim != 3
        or ao_gradient.ndim != 4
        or ao.shape[0] != p_alpha.shape[0]
        or ao_gradient.shape[:2] != (p_alpha.shape[0], 3)
    ):
        raise ValueError("incompatible batched density/AO feature shapes")
    density_matrix = torch.stack((p_alpha, p_beta), dim=1)
    density_matrix = 0.5 * (density_matrix + density_matrix.transpose(-1, -2))
    c0 = torch.einsum("bsmn,bgn->bsmg", density_matrix, ao)
    density = torch.einsum("bsmg,bgm->bsg", c0, ao)
    gradient = 2.0 * torch.einsum("bsmg,bxgm->bsxg", c0, ao_gradient)
    derivative_contraction = torch.einsum("bsmn,bxgn->bsxmg", density_matrix, ao_gradient)
    kinetic = 0.5 * torch.einsum(
        "bsxmg,bxgm->bsg",
        derivative_contraction,
        ao_gradient,
    )
    return density, gradient, kinetic


class _MixedPrecisionSpinDensityFeatures(torch.autograd.Function):
    """FP32 point descriptors with an explicitly FP64 physical VJP.

    The functional sees compact FP32 descriptors.  In
    the reverse pass, its FP32 local derivative fields are promoted before
    contraction with AO products.  This prevents the AO Fock/force reduction
    from silently becoming a long FP32 sum while retaining differentiable
    casts for force-loss double backward.
    """

    # Aspirin B4 profiling shows that 4,096 points is the current latency and
    # memory Pareto point: it is faster than 8,192 while reducing the peak
    # first-jet workspace by roughly 6 GiB, and 2,048 adds launch overhead.
    # Ethanol remains a single block at this size.
    point_block = int(os.environ.get("NAO_DENSITY_FEATURE_POINT_BLOCK", "4096"))

    @staticmethod
    def _contraction_dtype(reference: torch.Tensor) -> torch.dtype:
        policy = os.environ.get(
            "NAO_DENSITY_DERIVATIVE_CONTRACTION_DTYPE", "fp64"
        ).lower()
        if policy == "fp64":
            return reference.dtype
        if policy == "fp32":
            return torch.float32
        raise ValueError(
            "NAO_DENSITY_DERIVATIVE_CONTRACTION_DTYPE must be fp32 or fp64"
        )

    @staticmethod
    def _jvp_block(
        p,
        p_tangent,
        local_ao,
        local_ao_tangent,
        local_gradient,
        local_gradient_tangent,
    ):
        c0 = torch.einsum("bsmn,bgn->bsmg", p, local_ao)
        c0_tangent = torch.einsum(
            "bsmn,bgn->bsmg", p, local_ao_tangent
        )
        if p_tangent is not None:
            c0_tangent = c0_tangent + torch.einsum(
                "bsmn,bgn->bsmg", p_tangent, local_ao
            )
        density = torch.einsum(
            "bsmg,bgm->bsg", c0_tangent, local_ao
        ) + torch.einsum("bsmg,bgm->bsg", c0, local_ao_tangent)
        gradient = 2.0 * (
            torch.einsum("bsmg,bxgm->bsxg", c0_tangent, local_gradient)
            + torch.einsum(
                "bsmg,bxgm->bsxg", c0, local_gradient_tangent
            )
        )
        derivative = torch.einsum(
            "bsmn,bxgn->bsxmg", p, local_gradient
        )
        derivative_tangent = torch.einsum(
            "bsmn,bxgn->bsxmg", p, local_gradient_tangent
        )
        if p_tangent is not None:
            derivative_tangent = derivative_tangent + torch.einsum(
                "bsmn,bxgn->bsxmg", p_tangent, local_gradient
            )
        kinetic = 0.5 * (
            torch.einsum(
                "bsxmg,bxgm->bsg", derivative_tangent, local_gradient
            )
            + torch.einsum(
                "bsxmg,bxgm->bsg", derivative, local_gradient_tangent
            )
        )
        return density, gradient, kinetic

    @staticmethod
    def forward(
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        ao: torch.Tensor,
        ao_gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if p_alpha.ndim == 2:
            return _spin_density_features(
                p_alpha.to(NEURAL_DTYPE),
                p_beta.to(NEURAL_DTYPE),
                ao.to(NEURAL_DTYPE),
                ao_gradient.to(NEURAL_DTYPE),
            )
        # The batched kinetic contraction forms an internal
        # [batch, spin, xyz, AO, point] tensor.  At aspirin B8 a full-grid
        # contraction can request hundreds of MiB even though every output
        # point is independent.  Use the same point blocking already used by
        # the explicit JVP and VJP so the primal, first jet, and transpose all
        # have a grid-size-independent workspace.  Concatenation only joins
        # final descriptors; it does not alter any reduction order because
        # the feature algebra never reduces across points.
        alpha32 = p_alpha.to(NEURAL_DTYPE)
        beta32 = p_beta.to(NEURAL_DTYPE)
        ao32 = ao.to(NEURAL_DTYPE)
        gradient32 = ao_gradient.to(NEURAL_DTYPE)
        density_parts: list[torch.Tensor] = []
        gradient_parts: list[torch.Tensor] = []
        kinetic_parts: list[torch.Tensor] = []
        point_block = max(1, int(_MixedPrecisionSpinDensityFeatures.point_block))
        for start in range(0, ao32.shape[1], point_block):
            stop = min(start + point_block, ao32.shape[1])
            local_density, local_gradient, local_kinetic = (
                _spin_density_features_batch(
                    alpha32,
                    beta32,
                    ao32[:, start:stop],
                    gradient32[:, :, start:stop],
                )
            )
            density_parts.append(local_density)
            gradient_parts.append(local_gradient)
            kinetic_parts.append(local_kinetic)
        return (
            torch.cat(density_parts, dim=-1),
            torch.cat(gradient_parts, dim=-1),
            torch.cat(kinetic_parts, dim=-1),
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        p_alpha, p_beta, ao, ao_gradient = inputs
        ctx.unbatched = p_alpha.ndim == 2
        ctx.save_for_backward(p_alpha, p_beta, ao, ao_gradient)
        ctx.save_for_forward(p_alpha, p_beta, ao, ao_gradient)

    @staticmethod
    def jvp(
        ctx,
        p_alpha_tangent: torch.Tensor | None,
        p_beta_tangent: torch.Tensor | None,
        ao_tangent: torch.Tensor | None,
        ao_gradient_tangent: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact JVP of the qualified mixed-precision derivative contract.

        The released point descriptors are FP32, while the physical VJP
        promotes the functional's cotangents before the long AO contraction.  Computing
        this JVP in the physical input dtype makes forward-over-reverse use
        the transpose of that same qualified VJP instead of silently
        differentiating a lower-precision surrogate.
        """

        p_alpha, p_beta, ao, ao_gradient = ctx.saved_tensors
        unbatched = ctx.unbatched
        if unbatched:
            p_alpha = p_alpha.unsqueeze(0)
            p_beta = p_beta.unsqueeze(0)
            ao = ao.unsqueeze(0)
            ao_gradient = ao_gradient.unsqueeze(0)
            if p_alpha_tangent is not None:
                p_alpha_tangent = p_alpha_tangent.unsqueeze(0)
            if p_beta_tangent is not None:
                p_beta_tangent = p_beta_tangent.unsqueeze(0)
            if ao_tangent is not None:
                ao_tangent = ao_tangent.unsqueeze(0)
            if ao_gradient_tangent is not None:
                ao_gradient_tangent = ao_gradient_tangent.unsqueeze(0)

        physical_dtype = _MixedPrecisionSpinDensityFeatures._contraction_dtype(
            p_alpha
        )
        zeros_like = torch.zeros_like
        has_density_tangent = (
            p_alpha_tangent is not None or p_beta_tangent is not None
        )
        if os.environ.get("NAO_ASSUME_FIXED_DENSITY_JVP", "0") == "1":
            has_density_tangent = False
        if has_density_tangent:
            p_alpha_tangent = (
                zeros_like(p_alpha, dtype=physical_dtype)
                if p_alpha_tangent is None
                else p_alpha_tangent.to(physical_dtype)
            )
            p_beta_tangent = (
                zeros_like(p_beta, dtype=physical_dtype)
                if p_beta_tangent is None
                else p_beta_tangent.to(physical_dtype)
            )
        ao_tangent = (
            zeros_like(ao, dtype=physical_dtype)
            if ao_tangent is None
            else ao_tangent.to(physical_dtype)
        )
        ao_gradient_tangent = (
            zeros_like(ao_gradient, dtype=physical_dtype)
            if ao_gradient_tangent is None
            else ao_gradient_tangent.to(physical_dtype)
        )

        p = torch.stack((p_alpha, p_beta), dim=1).to(physical_dtype)
        p = 0.5 * (p + p.transpose(-1, -2))
        p_tangent = None
        if has_density_tangent:
            p_tangent = torch.stack(
                (p_alpha_tangent, p_beta_tangent), dim=1
            )
            p_tangent = 0.5 * (
                p_tangent + p_tangent.transpose(-1, -2)
            )
        ao = ao.to(physical_dtype)
        ao_gradient = ao_gradient.to(physical_dtype)

        # The kinetic JVP's derivative contraction has shape
        # [batch, spin, xyz, AO, point].  Materializing it for WC30 costs
        # roughly 1.7 GiB even though it is immediately reduced over AO and
        # xyz.  Evaluate the identical algebra in point blocks so its peak is
        # bounded independently of system size.
        density_blocks = []
        gradient_blocks = []
        kinetic_blocks = []
        point_block = max(1, int(_MixedPrecisionSpinDensityFeatures.point_block))
        for start in range(0, ao.shape[1], point_block):
            stop = min(ao.shape[1], start + point_block)
            local_ao = ao[:, start:stop]
            local_ao_tangent = ao_tangent[:, start:stop]
            local_gradient = ao_gradient[:, :, start:stop]
            local_gradient_tangent = ao_gradient_tangent[:, :, start:stop]
            local_density, local_density_gradient, local_kinetic = (
                _MixedPrecisionSpinDensityFeatures._jvp_block(
                    p,
                    p_tangent,
                    local_ao,
                    local_ao_tangent,
                    local_gradient,
                    local_gradient_tangent,
                )
            )
            density_blocks.append(local_density)
            gradient_blocks.append(local_density_gradient)
            kinetic_blocks.append(local_kinetic)
        density_tangent = torch.cat(density_blocks, dim=-1)
        gradient_tangent = torch.cat(gradient_blocks, dim=-1)
        kinetic_tangent = torch.cat(kinetic_blocks, dim=-1)
        if unbatched:
            density_tangent = density_tangent[0]
            gradient_tangent = gradient_tangent[0]
            kinetic_tangent = kinetic_tangent[0]
        return (
            density_tangent.to(NEURAL_DTYPE),
            gradient_tangent.to(NEURAL_DTYPE),
            kinetic_tangent.to(NEURAL_DTYPE),
        )

    @staticmethod
    def backward(
        ctx,
        density_bar: torch.Tensor,
        gradient_bar: torch.Tensor,
        kinetic_bar: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        p_alpha, p_beta, ao, ao_gradient = ctx.saved_tensors
        input_dtypes = (
            p_alpha.dtype,
            p_beta.dtype,
            ao.dtype,
            ao_gradient.dtype,
        )
        unbatched = ctx.unbatched
        if unbatched:
            p_alpha = p_alpha.unsqueeze(0)
            p_beta = p_beta.unsqueeze(0)
            ao = ao.unsqueeze(0)
            ao_gradient = ao_gradient.unsqueeze(0)
            density_bar = density_bar.unsqueeze(0)
            gradient_bar = gradient_bar.unsqueeze(0)
            kinetic_bar = kinetic_bar.unsqueeze(0)

        physical_dtype = _MixedPrecisionSpinDensityFeatures._contraction_dtype(
            p_alpha
        )
        p = torch.stack(
            (
                p_alpha.to(physical_dtype),
                p_beta.to(physical_dtype),
            ),
            dim=1,
        )
        p = 0.5 * (p + p.transpose(-1, -2))
        ao64 = ao.to(physical_dtype)
        gradient64 = ao_gradient.to(physical_dtype)
        density_bar = density_bar.to(physical_dtype)
        gradient_bar = gradient_bar.to(physical_dtype)
        kinetic_bar = kinetic_bar.to(physical_dtype)

        need_p = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        need_ao = ctx.needs_input_grad[2]
        need_gradient = ctx.needs_input_grad[3]
        p_parts: list[torch.Tensor] = []
        ao_parts: list[torch.Tensor] = []
        gradient_parts: list[torch.Tensor] = []
        points = int(ao64.shape[-2])
        block = _MixedPrecisionSpinDensityFeatures.point_block
        for start in range(0, points, block):
            stop = min(start + block, points)
            a = ao64[:, start:stop]
            derivative = gradient64[:, :, start:stop]
            # ``narrow`` has a vmap batching rule whereas Python slicing of a
            # BatchedTensor currently lowers through ``aten::alias`` without
            # one.  The distinction matters for vectorized second VJPs.
            extent = stop - start
            rho_bar = torch.narrow(density_bar, -1, start, extent)
            grad_bar = torch.narrow(gradient_bar, -1, start, extent)
            tau_bar = torch.narrow(kinetic_bar, -1, start, extent)

            # Project the point fields through the symmetric density matrix
            # once and reuse those bounded intermediates in both AO VJPs.
            #
            # Writing the contractions directly as, for example,
            #
            #   bsxg,bsmn,bxgn -> bxgm
            #
            # lets opt_einsum choose a path containing an AO-by-AO-by-point
            # temporary.  At aspirin B8 that temporary is about 6 GiB even
            # with a 2,048-point outer block.  The factorization below is the
            # same algebra (``p`` is explicitly symmetrized above), but its
            # largest temporary is [batch,spin,xyz,point,AO].  Besides making
            # the point-block contract real, it avoids projecting the same AO
            # field separately for the rho, grad-rho, and tau adjoints.
            projected_ao = None
            projected_gradient = None
            if need_ao or need_gradient:
                # Express these contractions with batched matmul and explicit
                # reductions rather than einsum.  In addition to avoiding
                # contraction-path surprises, these primitives have vmap
                # batching rules, which permits block Hessian-vector products
                # in canonical response calculations.
                projected_ao = torch.matmul(
                    p,
                    a.transpose(-1, -2).unsqueeze(1),
                ).transpose(-1, -2)
                projected_gradient = torch.matmul(
                    p.unsqueeze(2),
                    derivative.transpose(-1, -2).unsqueeze(1),
                ).transpose(-1, -2)

            if need_p:
                weighted_ao = rho_bar.unsqueeze(-1) * a.unsqueeze(1)
                local_p = torch.matmul(
                    weighted_ao.transpose(-1, -2),
                    a.unsqueeze(1),
                )
                weighted_gradient = (
                    grad_bar.unsqueeze(-1) * derivative.unsqueeze(1)
                ).sum(dim=2)
                local_p = local_p + 2.0 * torch.matmul(
                    weighted_gradient.transpose(-1, -2),
                    a.unsqueeze(1),
                )
                weighted_kinetic = (
                    tau_bar.unsqueeze(2).unsqueeze(-1)
                    * derivative.unsqueeze(1)
                )
                local_p = local_p + 0.5 * torch.matmul(
                    weighted_kinetic.transpose(-1, -2),
                    derivative.unsqueeze(1),
                ).sum(dim=2)
                p_parts.append(0.5 * (local_p + local_p.transpose(-1, -2)))

            if need_ao:
                assert projected_ao is not None
                assert projected_gradient is not None
                local_ao = 2.0 * (
                    rho_bar.unsqueeze(-1) * projected_ao
                ).sum(dim=1)
                local_ao = local_ao + 2.0 * (
                    grad_bar.unsqueeze(-1) * projected_gradient
                ).sum(dim=(1, 2))
                ao_parts.append(local_ao)

            if need_gradient:
                assert projected_ao is not None
                assert projected_gradient is not None
                local_gradient = 2.0 * (
                    grad_bar.unsqueeze(-1) * projected_ao.unsqueeze(2)
                ).sum(dim=1)
                local_gradient = local_gradient + (
                    tau_bar.unsqueeze(2).unsqueeze(-1) * projected_gradient
                ).sum(dim=1)
                gradient_parts.append(local_gradient)

        p_bar = sum(p_parts) if p_parts else None
        alpha_bar = None if p_bar is None else p_bar[:, 0]
        beta_bar = None if p_bar is None else p_bar[:, 1]
        ao_bar = torch.cat(ao_parts, dim=1) if ao_parts else None
        ao_gradient_bar = torch.cat(gradient_parts, dim=2) if gradient_parts else None
        if unbatched:
            alpha_bar = None if alpha_bar is None else alpha_bar[0]
            beta_bar = None if beta_bar is None else beta_bar[0]
            ao_bar = None if ao_bar is None else ao_bar[0]
            ao_gradient_bar = None if ao_gradient_bar is None else ao_gradient_bar[0]
        return (
            None if alpha_bar is None else alpha_bar.to(dtype=input_dtypes[0]),
            None if beta_bar is None else beta_bar.to(dtype=input_dtypes[1]),
            None if ao_bar is None else ao_bar.to(dtype=input_dtypes[2]),
            None if ao_gradient_bar is None else ao_gradient_bar.to(dtype=input_dtypes[3]),
        )


def _neural_spin_density_features(
    p_alpha: torch.Tensor,
    p_beta: torch.Tensor,
    ao: torch.Tensor,
    ao_gradient: torch.Tensor,
    *,
    neural_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the qualified FP32/FP64 point-feature boundary."""

    if neural_dtype == NEURAL_DTYPE and p_alpha.dtype in {
        NEURAL_DTYPE,
        PHYSICAL_DTYPE,
    }:
        return _MixedPrecisionSpinDensityFeatures.apply(
            p_alpha,
            p_beta,
            ao,
            ao_gradient,
        )
    if neural_dtype != p_alpha.dtype:
        raise TypeError("neural descriptors must use float32 or float64")
    if p_alpha.ndim == 2:
        return _spin_density_features(
            p_alpha,
            p_beta,
            ao.to(neural_dtype),
            ao_gradient.to(neural_dtype),
        )
    return _spin_density_features_batch(
        p_alpha,
        p_beta,
        ao.to(neural_dtype),
        ao_gradient.to(neural_dtype),
    )


def _factor_spin_density_features(
    factors,
    ao: torch.Tensor,
    ao_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build spin density features directly from occupied AO factors.

    This is the density-factor analogue of :func:`_spin_density_features`.
    It avoids materializing either spin density matrix and reduces the
    contractions from ``O(N_ao^2 N_q)`` to
    ``O(N_ao N_occ N_q)``.  Restricted occupations are split equally between
    alpha and beta, the usual restricted (RKS) convention.
    """

    if factors.restricted:
        channel_specs = (
            (factors.channels[0], 0.5 * factors.occupations[0]),
            (factors.channels[0], 0.5 * factors.occupations[0]),
        )
    else:
        channel_specs = tuple(zip(factors.channels, factors.occupations, strict=True))

    densities = []
    gradients = []
    kinetics = []
    for coefficients, occupations in channel_specs:
        occupations = occupations.to(
            device=coefficients.device,
            dtype=coefficients.real.dtype,
        )
        weighted = coefficients * occupations.clamp_min(0.0).sqrt().unsqueeze(0)
        orbitals = ao @ weighted
        orbital_gradients = torch.einsum("xgm,mi->xgi", ao_gradient, weighted)
        densities.append(orbitals.abs().square().sum(-1).real)
        gradients.append(
            2.0
            * torch.einsum(
                "gi,xgi->xg",
                orbitals.conj(),
                orbital_gradients,
            ).real
        )
        kinetics.append(0.5 * orbital_gradients.abs().square().sum((0, 2)).real)
    return (
        torch.stack(densities),
        torch.stack(gradients),
        torch.stack(kinetics),
    )


class FixedGridResponseController(nn.Module):
    """Detach controller geometry response while retaining parameter gradients.

    The wrapped controller is evaluated at a detached copy of the nuclear
    coordinates.  Its atom-local offsets, radial Jacobians, and measure
    multipliers therefore remain differentiable with respect to controller
    parameters but are constant in the nuclear derivative.  The live parent
    centers are then restored so AO-center motion and Becke-partition response
    remain part of the fixed-grid force.
    """

    def __init__(self, controller: nn.Module) -> None:
        super().__init__()
        self.controller = controller
        self.config = controller.config

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        frozen_positions = positions.detach()
        coordinates, weights, diagnostics = self.controller(
            frozen_positions,
            template,
            **kwargs,
        )
        frozen_centers = frozen_positions[..., template.parent_atoms, :]
        live_centers = positions[..., template.parent_atoms, :]
        coordinates = live_centers + (coordinates - frozen_centers)
        return coordinates, weights, diagnostics

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(
            p_alpha,
            p_beta,
        )

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)


class PrincipalAxisBodyFrameController(nn.Module):
    """Evaluate a grid controller in the instantaneous global SG-1 frame.

    Only the controller is canonicalized.  Its body-frame nodes are mapped
    back to the laboratory frame before AO evaluation, Becke partitioning,
    and XC integration.  Consequently all electronic tensors remain in the
    original laboratory AO basis and autograd contains the complete SG-1
    coordinate connection without requiring a geometry-dependent AO-basis
    transformation.
    """

    def __init__(self, controller: nn.Module) -> None:
        super().__init__()
        self.controller = controller
        self.config = controller.config

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        charges = template.atomic_numbers.to(
            device=positions.device,
            dtype=positions.dtype,
        )
        if positions.ndim == 2:
            frame = principal_axis_positions(positions, charges)
            body_coordinates, weights, diagnostics = self.controller(
                frame.positions,
                template,
                **kwargs,
            )
            laboratory_coordinates = (
                body_coordinates @ frame.rotation + frame.center
            )
        elif positions.ndim == 3:
            frame = principal_axis_positions_batch(positions, charges)
            body_coordinates, weights, diagnostics = self.controller(
                frame.positions,
                template,
                **kwargs,
            )
            laboratory_coordinates = (
                body_coordinates @ frame.rotation + frame.center[:, None, :]
            )
        else:
            raise ValueError(
                "positions must have shape [atoms,3] or [batch,atoms,3]"
            )
        return (
            laboratory_coordinates,
            weights,
            diagnostics
            | {
                "molecular_frame_minimum_relative_gap": (
                    frame.minimum_relative_gap
                ),
                "molecular_frame_determinant": frame.determinant,
            },
        )

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(p_alpha, p_beta)

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)

    def set_electronic_state(self, values: torch.Tensor):
        setter = getattr(self.controller, "set_electronic_state", None)
        return None if setter is None else setter(values)


class TopologySpectralBodyFrameController(nn.Module):
    """Evaluate only the grid controller in a graph-spectral body frame.

    The resulting nodes are mapped back to the laboratory frame before all
    AO, Becke, and XC work.  This is the graph-topology analogue of
    :class:`PrincipalAxisBodyFrameController` and provides a clean authority
    against complete electronic-state canonicalization.
    """

    def __init__(
        self,
        controller: nn.Module,
        *,
        reference_positions: torch.Tensor | np.ndarray | None = None,
        nuclear_charges: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.controller = controller
        self.config = controller.config
        if (reference_positions is None) != (nuclear_charges is None):
            raise ValueError(
                "reference_positions and nuclear_charges must be provided together"
            )
        topology_weights = torch.empty(0, 2, dtype=torch.float64)
        if reference_positions is not None:
            reference = torch.as_tensor(reference_positions, dtype=torch.float64)
            charges = torch.as_tensor(nuclear_charges, dtype=torch.float64)
            topology_weights = _topology_spectral_weights(reference, charges)
        # Connectivity and graph-Laplacian modes are fixed metadata for one
        # molecular topology.  Caching them is not merely a speed optimization:
        # a torch.func JVP tensor has no host data pointer, so topology discovery
        # must occur before entering the exact mixed-force transform.
        self.register_buffer(
            "topology_weights",
            topology_weights,
            persistent=False,
        )

    def _weights(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        if self.topology_weights.numel() == 0:
            weights = _topology_spectral_weights(positions, charges)
            self.topology_weights = weights.detach()
        return self.topology_weights.to(
            device=positions.device,
            dtype=positions.dtype,
        )

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        charges = template.atomic_numbers.to(
            device=positions.device,
            dtype=positions.dtype,
        )
        topology_weights = self._weights(positions, charges)
        if positions.ndim == 2:
            frame = topology_spectral_positions(
                positions,
                charges,
                topology_weights=topology_weights,
            )
            body_coordinates, weights, diagnostics = self.controller(
                frame.positions, template, **kwargs
            )
            laboratory_coordinates = body_coordinates @ frame.rotation + frame.center
        elif positions.ndim == 3:
            frame = topology_spectral_positions_batch(
                positions,
                charges,
                topology_weights=topology_weights,
            )
            body_coordinates, weights, diagnostics = self.controller(
                frame.positions, template, **kwargs
            )
            laboratory_coordinates = (
                body_coordinates @ frame.rotation + frame.center[:, None, :]
            )
        else:
            raise ValueError(
                "positions must have shape [atoms,3] or [batch,atoms,3]"
            )
        return laboratory_coordinates, weights, diagnostics | {
            "molecular_frame_minimum_relative_gap": frame.minimum_relative_gap,
            "molecular_frame_determinant": frame.determinant,
        }

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(p_alpha, p_beta)

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)

    def set_electronic_state(self, values: torch.Tensor):
        setter = getattr(self.controller, "set_electronic_state", None)
        return None if setter is None else setter(values)


class LearnedMomentBodyFrameController(nn.Module):
    """Evaluate a controller in its trainable reference-free global frame."""

    def __init__(self, controller: nn.Module) -> None:
        super().__init__()
        if getattr(controller, "global_body_frame_head", None) is None:
            raise ValueError("controller has no learned global moment frame")
        self.controller = controller
        self.config = controller.config

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        body, axes, center, frame_diagnostics = self.controller.global_body_frame_head(
            positions,
            template.atomic_numbers,
        )
        body_coordinates, weights, diagnostics = self.controller(
            body,
            template,
            **kwargs,
        )
        if positions.ndim == 2:
            laboratory_coordinates = body_coordinates @ axes.mT + center
        else:
            laboratory_coordinates = (
                body_coordinates @ axes.transpose(-1, -2) + center[:, None, :]
            )
        return laboratory_coordinates, weights, diagnostics | {
            "molecular_frame_first_norm": frame_diagnostics["frame_first_norm"],
            "molecular_frame_second_norm": frame_diagnostics["frame_second_norm"],
            "molecular_frame_quality": frame_diagnostics["frame_quality"],
            "molecular_frame_determinant": frame_diagnostics["frame_determinant"],
        }

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(p_alpha, p_beta)

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)

    def set_electronic_state(self, values: torch.Tensor):
        setter = getattr(self.controller, "set_electronic_state", None)
        return None if setter is None else setter(values)


class DetachedXCMeasureResponseController(nn.Module):
    """Diagnostic path with live positions and frozen XC-reweight response.

    Values of the geometry-dependent residual measure remain in the scalar
    energy, but their nuclear derivative is removed.  Comparing this path to
    the fixed-grid and full paths gives an additive decomposition into
    position and residual-measure response.  This wrapper is diagnostic only;
    production energy and forces never use it.
    """

    def __init__(self, controller: nn.Module) -> None:
        super().__init__()
        self.controller = controller
        self.config = controller.config

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        coordinates, weights, diagnostics = self.controller(
            positions,
            template,
            **kwargs,
        )
        raw = diagnostics.get("raw_atomic_measure_multiplier")
        if raw is None:
            return coordinates, weights, diagnostics
        return (
            coordinates,
            weights,
            diagnostics
            | {"raw_atomic_measure_multiplier": raw.detach()},
        )

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(
            p_alpha,
            p_beta,
        )

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)


class DetachedGeometryResidualResponseController(nn.Module):
    """Diagnostic path with live grid geometry and frozen residual response."""

    def __init__(self, controller: nn.Module) -> None:
        super().__init__()
        self.controller = controller
        self.config = controller.config

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        coordinates, weights, diagnostics = self.controller(
            positions,
            template,
            **kwargs,
        )
        residual = diagnostics.get("geometry_residual_energy")
        if residual is None:
            return coordinates, weights, diagnostics
        return (
            coordinates,
            weights,
            diagnostics | {
                "geometry_residual_energy": residual.detach(),
            },
        )

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ):
        return self.controller.set_teacher_density_context(
            p_alpha,
            p_beta,
        )

    def restore_teacher_density_context(self, previous) -> None:
        self.controller.restore_teacher_density_context(previous)


class DifferentiableGeometryAdaptiveXCFunctional(nn.Module):
    """Torch-native learned-grid XC energy with differentiable point motion."""

    def __init__(
        self,
        functional: nn.Module,
        template: ClassicalGridTemplate,
        controller: (GeometryAdaptiveGridController | GeometryDiffeomorphicTransportController),
        *,
        measure_mode: TransportMeasureMode = "complete",
        atomic_measure_mode: AtomicGridMeasureMode = "pushforward",
        fixed_block_multipliers: torch.Tensor | None = None,
        checkpoint_ao_vjp: bool = False,
        ao_backend: str = "gaussian",
        nao_spacing: float = 0.002,
        nao_maximum_radius: float | None = None,
        nao_compact_relative_amplitude: float = 1.0e-7,
        nao_compact_minimum_switch_width: float = 0.4,
    ) -> None:
        super().__init__()
        self.functional = functional
        self.template = template
        self.controller = controller
        self.measure_mode = measure_mode
        if atomic_measure_mode not in {"reference", "pushforward"}:
            raise ValueError("atomic measure mode must be 'reference' or 'pushforward'")
        self.atomic_measure_mode = atomic_measure_mode
        if fixed_block_multipliers is None:
            fixed_block_multipliers = torch.empty(0, dtype=template.raw_weights.dtype)
        fixed_block_multipliers = torch.as_tensor(
            fixed_block_multipliers,
            dtype=template.raw_weights.dtype,
            device=template.raw_weights.device,
        )
        if fixed_block_multipliers.numel() not in {
            0,
            len(template.block_atoms),
        }:
            raise ValueError("fixed block multipliers must match the radial-shell blocks")
        if bool(torch.any(fixed_block_multipliers < 0)):
            raise ValueError("fixed block multipliers must be nonnegative")
        self.register_buffer("fixed_block_multipliers", fixed_block_multipliers)
        self.register_buffer(
            "_atomic_grid_size_bound_shape",
            torch.zeros(
                int(template.maximum_atom_grid_size),
                0,
                dtype=torch.long,
                device=template.offsets.device,
            ),
            persistent=False,
        )
        self.last_diagnostics: dict[str, torch.Tensor] | None = None
        self.last_transport_grid = None
        self.last_transport_grids = None
        self._geometry_cache_key = None
        self._geometry_cache_value = None
        # Optional, non-persistent electronic reference used by derivative-
        # consistent Bregman training.  The matrices are installed only for
        # the duration of one explicit electronic-state context.  Keeping
        # them out of the module state_dict makes this a functional
        # evaluation mode rather than a learned geometry-only correction.
        self._reference_center_p_alpha: torch.Tensor | None = None
        self._reference_center_p_beta: torch.Tensor | None = None
        self.geometry_cache_hits = 0
        self.geometry_cache_misses = 0
        self.checkpoint_ao_vjp = bool(checkpoint_ao_vjp)
        self.ao_backend = "gaussian"
        self.compiled_nao_basis = None
        self.compiled_nao_basis_fp32 = None
        self.nao_compact_cutoffs = None
        self.nao_compact_switch_widths = None
        self.nao_spacing = float(nao_spacing)
        self.nao_maximum_radius = nao_maximum_radius
        self.nao_compact_relative_amplitude = float(
            nao_compact_relative_amplitude
        )
        self.nao_compact_minimum_switch_width = float(
            nao_compact_minimum_switch_width
        )
        self.last_compact_ao_diagnostics: dict[str, Any] | None = None
        self.set_ao_backend(ao_backend)
        self.context_integration_plan = None

    def set_reference_center_densities(
        self,
        p_alpha: torch.Tensor | None,
        p_beta: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Select an explicit electronic reference for Bregman centering.

        Passing ``None, None`` disables centering.  Otherwise the two AO
        density batches must match every subsequently evaluated physical
        density batch.  The returned pair is the previous context and may be
        restored by a caller-side context manager.
        """

        if (p_alpha is None) != (p_beta is None):
            raise ValueError("both reference spin densities must be set together")
        if p_alpha is not None and p_beta is not None:
            if p_alpha.shape != p_beta.shape or p_alpha.ndim not in {2, 3}:
                raise ValueError(
                    "reference spin densities must have equal [ao,ao] or "
                    "[batch,ao,ao] shapes"
                )
        previous = (
            self._reference_center_p_alpha,
            self._reference_center_p_beta,
        )
        self._reference_center_p_alpha = p_alpha
        self._reference_center_p_beta = p_beta
        return previous

    def _reference_center_batch(
        self,
        reference: torch.Tensor,
        physical: torch.Tensor,
    ) -> torch.Tensor:
        """Move/broadcast one reference spin matrix to a physical batch."""

        local = reference.to(device=physical.device, dtype=physical.dtype)
        if physical.ndim == 2:
            if local.ndim == 3 and local.shape[0] == 1:
                local = local[0]
        elif physical.ndim == 3 and local.ndim == 2:
            local = local.unsqueeze(0).expand(physical.shape[0], -1, -1)
        if local.shape != physical.shape:
            raise ValueError(
                "reference and physical density shapes disagree: "
                f"{tuple(local.shape)} versus {tuple(physical.shape)}"
            )
        return local
        self.last_point_plan_diagnostics: dict[str, Any] | None = None
        self.features = functional.features

    def clear_geometry_cache(self) -> None:
        self._geometry_cache_key = None
        self._geometry_cache_value = None

    def set_checkpoint_ao_vjp(self, enabled: bool = True) -> None:
        """Trade AO recomputation for a smaller force-training graph.

        The AO kernels are analytic Torch expressions.  Non-reentrant
        checkpointing discards their large point/AO intermediates during the
        forward pass and recomputes them in the coordinate VJP.  Unlike a
        detached custom kernel, this retains mixed second derivatives needed
        to optimize a moving grid from nuclear-force loss.
        """

        self.checkpoint_ao_vjp = bool(enabled)

    def set_ao_backend(
        self,
        backend: str,
        *,
        nao_spacing: float | None = None,
        nao_maximum_radius: float | None = None,
        compact_relative_amplitude: float | None = None,
        compact_minimum_switch_width: float | None = None,
    ) -> None:
        """Select Gaussian, dense tabulated, or finite-support tabulated AOs.

        ``nao_compact`` evaluates only active point--shell pairs and then
        materializes the dense-small ethanol AO fields at the functional boundary.
        The latter is deliberate: the dense-small training plan benefits from
        compact radial work while retaining the established batched density
        and projected-Fock contractions.
        """

        if backend not in {"gaussian", "nao_exact", "nao_compact"}:
            raise ValueError(
                "AO backend must be 'gaussian', 'nao_exact', or 'nao_compact'"
            )
        if nao_spacing is not None:
            self.nao_spacing = float(nao_spacing)
        if nao_maximum_radius is not None:
            self.nao_maximum_radius = float(nao_maximum_radius)
        if compact_relative_amplitude is not None:
            self.nao_compact_relative_amplitude = float(
                compact_relative_amplitude
            )
        if compact_minimum_switch_width is not None:
            self.nao_compact_minimum_switch_width = float(
                compact_minimum_switch_width
            )
        if self.nao_spacing <= 0.0:
            raise ValueError("NAO spacing must be positive")
        if not 0.0 < self.nao_compact_relative_amplitude < 1.0:
            raise ValueError("compact NAO relative amplitude must lie in (0,1)")
        if self.nao_compact_minimum_switch_width <= 0.0:
            raise ValueError("compact NAO switch width must be positive")

        self.ao_backend = str(backend)
        self.compiled_nao_basis = None
        self.compiled_nao_basis_fp32 = None
        self.nao_compact_cutoffs = None
        self.nao_compact_switch_widths = None
        self.last_compact_ao_diagnostics = None
        if backend == "gaussian":
            self.clear_geometry_cache()
            return

        from model.nao.compile_gaussian_basis import compile_gaussian_basis

        compact = backend == "nao_compact"
        maximum_radius = self.nao_maximum_radius
        if compact and maximum_radius is None:
            maximum_radius = 18.0
        self.compiled_nao_basis = compile_gaussian_basis(
            self.template.basis,
            spacing=self.nao_spacing,
            maximum_radius=maximum_radius,
            compact_only=compact,
        )
        self.compiled_nao_basis_fp32 = self.compiled_nao_basis.to(
            device=self.template.atomic_numbers.device,
            dtype=torch.float32,
        )
        if compact:
            from model.nao.compact import derive_shell_cutoffs

            cutoffs, widths = derive_shell_cutoffs(
                self.template.basis,
                relative_amplitude=self.nao_compact_relative_amplitude,
                maximum_radius=float(maximum_radius),
                minimum_switch_width=self.nao_compact_minimum_switch_width,
            )
            self.nao_compact_cutoffs = cutoffs
            self.nao_compact_switch_widths = widths
        self.clear_geometry_cache()

    def set_context_integration_plan(self, plan: Any | None) -> None:
        """Install a fixed Q1/Q2/Q3 point budget for AO and XC evaluation."""

        if plan is not None:
            plan.validate(self.template.atomic_grid_sizes)
        self.context_integration_plan = plan
        self.last_point_plan_diagnostics = None if plan is None else plan.diagnostics()
        self.clear_geometry_cache()

    @contextmanager
    def _teacher_density_context(
        self,
        p_alpha: torch.Tensor | None,
        p_beta: torch.Tensor | None,
    ):
        mode = getattr(
            getattr(self.controller, "config", None),
            "point_feature_mode",
            "geometry",
        )
        if mode != "teacher":
            yield
            return
        if p_alpha is None or p_beta is None:
            raise RuntimeError(
                "teacher point-feature mode requires controller density "
                "matrices"
            )
        previous = self.controller.set_teacher_density_context(
            p_alpha,
            p_beta,
        )
        try:
            yield
        finally:
            self.controller.restore_teacher_density_context(previous)

    def train(self, mode: bool = True):
        if mode:
            self.clear_geometry_cache()
        return super().train(mode)

    @staticmethod
    def _cache_key(positions: torch.Tensor):
        value = positions.detach().to(device="cpu").contiguous()
        return (
            str(positions.device),
            str(positions.dtype),
            tuple(positions.shape),
            value.numpy().tobytes(),
        )

    def _normalize_xc_measure_multiplier(
        self,
        weights: torch.Tensor,
        raw_multiplier: torch.Tensor,
    ) -> torch.Tensor:
        """Preserve every atom's partitioned XC integration measure."""

        if weights.shape != raw_multiplier.shape:
            raise ValueError(
                "XC weights and raw residual multipliers must match"
            )
        rows = []
        start = 0
        for size_tensor in self.template.atomic_grid_sizes:
            stop = start + int(size_tensor)
            local_weight = weights[..., start:stop]
            local_raw = raw_multiplier[..., start:stop]
            numerator = local_weight.sum(dim=-1, keepdim=True)
            denominator = (
                local_weight * local_raw
            ).sum(dim=-1, keepdim=True)
            rows.append(
                local_raw * numerator / denominator.clamp_min(1.0e-30)
            )
            start = stop
        return torch.cat(rows, dim=-1)

    def _xc_effective_point_count(
        self,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Return molecular-weight effective point counts for every atom.

        Vectorized over atoms with a per-template point -> atom index (the per-atom
        loop synchronized the device once per atom on every grid build)."""

        sizes = self.template.atomic_grid_sizes
        key = (id(self.template), str(weights.device))
        cache = self.__dict__.setdefault("_point_atom_index_cache", {})
        index = cache.get(key)
        if index is None or index[0] is not self.template:
            atom_index = torch.repeat_interleave(
                torch.arange(len(sizes), device=weights.device),
                torch.as_tensor(sizes, device=weights.device),
            )
            cache.clear()
            cache[key] = index = (self.template, atom_index)
        atom_index = index[1]
        shape = weights.shape[:-1] + (len(sizes),)
        dim = weights.ndim - 1
        total = weights.new_zeros(shape).index_add_(dim, atom_index, weights)
        squares = weights.new_zeros(shape).index_add_(dim, atom_index, weights.square())
        return total.square() / squares.clamp_min(1.0e-30)

    @staticmethod
    def _add_geometry_residual(
        grid_energy: torch.Tensor,
        diagnostics: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        if diagnostics is None:
            return grid_energy
        residual = diagnostics.get("geometry_residual_energy")
        if residual is None:
            return grid_energy
        residual = residual.to(grid_energy)
        if residual.shape != grid_energy.shape:
            residual = residual.reshape(grid_energy.shape)
        return grid_energy + residual

    def _build_geometry(
        self, positions: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        physical_dtype = require_physical_dtype("nuclear positions", positions)
        coordinates, controller_atomic_weights, diagnostics = self.controller(
            positions,
            self.template,
        )
        coordinates = coordinates.to(dtype=physical_dtype)
        controller_atomic_weights = controller_atomic_weights.to(
            dtype=physical_dtype
        )
        diagnostics = {
            name: (
                value.to(dtype=physical_dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value
            )
            for name, value in diagnostics.items()
        }
        transport = assemble_transport_grid(
            self.template,
            positions,
            coordinates,
            radial_jacobian=diagnostics["radial_jacobian"],
            angular_jacobian=diagnostics.get("angular_jacobian"),
            atomic_weights=(
                controller_atomic_weights
                if "native_atomic_weights" in diagnostics
                else None
            ),
            measure_mode=self.measure_mode,
        )
        raw_multiplier = diagnostics.get(
            "raw_atomic_measure_multiplier"
        )
        multiplier = diagnostics["atomic_measure_multiplier"]
        if raw_multiplier is not None:
            multiplier = self._normalize_xc_measure_multiplier(
                transport.grid_weights,
                raw_multiplier,
            )
            diagnostics = diagnostics | {
                "atomic_measure_multiplier": multiplier,
            }
        symmetry_multiplier = diagnostics.get(
            "symmetry_operator_multiplier"
        )
        if symmetry_multiplier is None:
            symmetry_multiplier = torch.ones_like(transport.grid_weights)
        elif symmetry_multiplier.shape != transport.grid_weights.shape:
            raise ValueError(
                "symmetry operator multiplier must be point resolved"
            )
        weights = transport.grid_weights * multiplier * symmetry_multiplier
        atomic_weights = (
            transport.reference_atomic_weights
            if self.atomic_measure_mode == "reference"
            else transport.pushed_atomic_weights
        ) * symmetry_multiplier
        require_physical_dtype(
            "adaptive grid state",
            transport.coordinates,
            transport.radial_jacobian,
            transport.angular_jacobian,
            transport.partition,
            weights,
            atomic_weights,
        )
        if self.fixed_block_multipliers.numel():
            normalized = normalize_transport_block_multipliers(
                weights,
                self.fixed_block_multipliers,
                self.template.point_blocks,
                self.template.block_atoms,
                len(self.template.atomic_numbers),
            )
            weights = weights * normalized[self.template.point_blocks]
            diagnostics = diagnostics | {
                "maximum_fixed_block_multiplier": normalized.max(),
                "minimum_fixed_block_multiplier": normalized.min(),
            }
        diagnostics = diagnostics | {
            "xc_effective_point_count": (
                self._xc_effective_point_count(weights)
            ),
        }
        return transport, weights, atomic_weights, diagnostics

    def _geometry(
        self, positions: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cacheable = not self.training and not positions.requires_grad
        if not cacheable:
            return self._build_geometry(positions)
        key = self._cache_key(positions)
        if key == self._geometry_cache_key:
            self.geometry_cache_hits += 1
            return self._geometry_cache_value
        self.geometry_cache_misses += 1
        with torch.no_grad():
            value = self._build_geometry(positions)
        self._geometry_cache_key = key
        self._geometry_cache_value = value
        return value

    def _build_geometry_batch(
        self,
        positions: torch.Tensor,
        *,
        precomputed_controller_features: list[torch.Tensor] | None = None,
    ) -> tuple[
        list[Any],
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Build a homogeneous controller batch with exact per-frame Becke."""

        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("batched positions must have shape [batch,atoms,3]")
        physical_dtype = require_physical_dtype("nuclear positions", positions)
        if precomputed_controller_features is None:
            coordinates, controller_atomic_weights, diagnostics = self.controller(
                positions,
                self.template,
            )
        else:
            forward_batch = getattr(self.controller, "forward_batch", None)
            if forward_batch is None:
                raise TypeError(
                    "shared controller features require a vectorized grid controller"
                )
            coordinates, controller_atomic_weights, diagnostics = forward_batch(
                positions,
                self.template,
                precomputed_features=precomputed_controller_features,
            )
        coordinates = coordinates.to(dtype=physical_dtype)
        controller_atomic_weights = controller_atomic_weights.to(
            dtype=physical_dtype
        )
        diagnostics = {
            name: (
                value.to(dtype=physical_dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value
            )
            for name, value in diagnostics.items()
        }
        transports = []
        weights = []
        atomic_weights = []
        multipliers = []
        effective_counts = []
        for batch_index in range(positions.shape[0]):
            local_diagnostics = {
                name: (
                    value[batch_index]
                    if torch.is_tensor(value)
                    and value.ndim
                    and value.shape[0] == positions.shape[0]
                    else value
                )
                for name, value in diagnostics.items()
            }
            transport = assemble_transport_grid(
                self.template,
                positions[batch_index],
                coordinates[batch_index],
                radial_jacobian=local_diagnostics["radial_jacobian"],
                angular_jacobian=local_diagnostics.get("angular_jacobian"),
                atomic_weights=(
                    controller_atomic_weights[batch_index]
                    if "native_atomic_weights" in local_diagnostics
                    else None
                ),
                measure_mode=self.measure_mode,
            )
            raw_multiplier = local_diagnostics.get(
                "raw_atomic_measure_multiplier"
            )
            multiplier = local_diagnostics[
                "atomic_measure_multiplier"
            ]
            if raw_multiplier is not None:
                multiplier = self._normalize_xc_measure_multiplier(
                    transport.grid_weights,
                    raw_multiplier,
                )
            symmetry_multiplier = local_diagnostics.get(
                "symmetry_operator_multiplier"
            )
            if symmetry_multiplier is None:
                symmetry_multiplier = torch.ones_like(
                    transport.grid_weights
                )
            elif symmetry_multiplier.shape != transport.grid_weights.shape:
                raise ValueError(
                    "symmetry operator multiplier must be point resolved"
                )
            local_weights = (
                transport.grid_weights
                * multiplier
                * symmetry_multiplier
            )
            local_atomic_weights = (
                transport.reference_atomic_weights
                if self.atomic_measure_mode == "reference"
                else transport.pushed_atomic_weights
            ) * symmetry_multiplier
            require_physical_dtype(
                "adaptive grid state",
                transport.coordinates,
                transport.radial_jacobian,
                transport.angular_jacobian,
                transport.partition,
                local_weights,
                local_atomic_weights,
            )
            if self.fixed_block_multipliers.numel():
                normalized = normalize_transport_block_multipliers(
                    local_weights,
                    self.fixed_block_multipliers,
                    self.template.point_blocks,
                    self.template.block_atoms,
                    len(self.template.atomic_numbers),
                )
                local_weights = local_weights * normalized[self.template.point_blocks]
            transports.append(transport)
            weights.append(local_weights)
            atomic_weights.append(local_atomic_weights)
            multipliers.append(multiplier)
            effective_counts.append(
                self._xc_effective_point_count(local_weights)
            )
        stacked_weights = torch.stack(weights)
        stacked_atomic_weights = torch.stack(atomic_weights)
        diagnostics = diagnostics | {
            "atomic_measure_multiplier": torch.stack(multipliers),
            "xc_effective_point_count": torch.stack(effective_counts),
            "minimum_transport_jacobian": torch.stack(
                [value.transport_jacobian.min() for value in transports]
            ).min(),
            "maximum_transport_jacobian": torch.stack(
                [value.transport_jacobian.max() for value in transports]
            ).max(),
        }
        return (
            transports,
            stacked_weights,
            stacked_atomic_weights,
            diagnostics,
        )

    def _eval_ao(
        self,
        positions: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ao_backend == "nao_compact":
            from model.nao.compact import build_compact_shell_plan, compact_to_dense, eval_compact_nao

            collocation_policy = os.environ.get(
                "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
            ).lower()
            if collocation_policy not in {"fp32", "fp64"}:
                raise ValueError(
                    "NAO_COMPACT_COLLOCATION_DTYPE must be fp32 or fp64"
                )
            local_positions = (
                positions.float() if collocation_policy == "fp32" else positions
            )
            local_coordinates = (
                coordinates.float()
                if collocation_policy == "fp32"
                else coordinates
            )
            representation = (
                self.compiled_nao_basis_fp32
                if collocation_policy == "fp32"
                else self.compiled_nao_basis
            )
            plan = build_compact_shell_plan(
                self.template.basis,
                local_positions,
                local_coordinates,
                self.nao_compact_cutoffs.to(local_positions),
                self.nao_compact_switch_widths.to(local_positions),
            )
            blocks = eval_compact_nao(
                representation,
                local_positions,
                local_coordinates,
                plan,
            )
            values, gradients = compact_to_dense(
                self.template.basis,
                blocks,
                len(coordinates),
            )
            return values, gradients
        if self.ao_backend == "nao_exact":
            from model.nao.eval_reference import eval_nao_and_grad

            return eval_nao_and_grad(
                self.compiled_nao_basis,
                positions,
                coordinates,
            )
        from model.grids.ao import eval_ao_and_grad

        if not self.checkpoint_ao_vjp or not torch.is_grad_enabled():
            return eval_ao_and_grad(self.template.basis, positions, coordinates)
        from torch.utils.checkpoint import checkpoint

        def evaluate(
            local_positions: torch.Tensor,
            local_coordinates: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return eval_ao_and_grad(
                self.template.basis,
                local_positions,
                local_coordinates,
            )

        return checkpoint(
            evaluate,
            positions,
            coordinates,
            use_reentrant=False,
            determinism_check="none",
        )

    def _eval_compact_local_grid_batch(
        self,
        positions: torch.Tensor,
        coordinates: torch.Tensor,
    ):
        """Evaluate compact AOs directly into differentiable spatial tiles.

        This is the local counterpart of ``_eval_ao_batch``.  Integer shell
        membership and tile metadata are execution topology; only the compact
        AO values and gradients participate in geometry differentiation.  The
        returned plans therefore retain the exact AO coordinate graph without
        ever materializing ``[batch, point, global-AO]`` fields.
        """

        if self.ao_backend != "nao_compact":
            raise RuntimeError("local compact grid requested for a non-compact AO backend")
        from model.nao.compact import build_compact_shell_plan, eval_compact_nao
        from model.nao.grid_batches import (
            build_padded_local_grid_batches,
        )

        collocation_policy = os.environ.get(
            "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
        ).lower()
        if collocation_policy not in {"fp32", "fp64"}:
            raise ValueError("NAO_COMPACT_COLLOCATION_DTYPE must be fp32 or fp64")
        local_positions = (
            positions.float() if collocation_policy == "fp32" else positions
        )
        local_coordinates = (
            coordinates.float()
            if collocation_policy == "fp32"
            else coordinates
        )
        representation = (
            self.compiled_nao_basis_fp32
            if collocation_policy == "fp32"
            else self.compiled_nao_basis
        )
        tile_points = int(
            os.environ.get("NAO_TRAIN_DENSITY_TILE_POINTS", "256")
        )
        rows = []
        for frame_positions, frame_coordinates in zip(
            local_positions, local_coordinates, strict=True
        ):
            shell_plan = build_compact_shell_plan(
                self.template.basis,
                frame_positions,
                frame_coordinates,
                self.nao_compact_cutoffs.to(frame_positions),
                self.nao_compact_switch_widths.to(frame_positions),
            )
            blocks = eval_compact_nao(
                representation,
                frame_positions,
                frame_coordinates,
                shell_plan,
            )
            rows.append(
                build_padded_local_grid_batches(
                    self.template.basis,
                    blocks,
                    frame_coordinates,
                    batch_size=tile_points,
                    spatial_sort=True,
                )
            )
        return tuple(rows)

    def _eval_ao_batch(
        self,
        positions: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ao_backend == "nao_compact":
            if os.environ.get("NAO_BATCHED_COMPACT_DENSE", "1") == "1":
                from model.nao.compact import build_compact_shell_plan, eval_compact_nao_batch_dense

                collocation_policy = os.environ.get(
                    "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
                ).lower()
                if collocation_policy not in {"fp32", "fp64"}:
                    raise ValueError(
                        "NAO_COMPACT_COLLOCATION_DTYPE must be fp32 or fp64"
                    )
                local_positions = (
                    positions.float()
                    if collocation_policy == "fp32"
                    else positions
                )
                local_coordinates = (
                    coordinates.float()
                    if collocation_policy == "fp32"
                    else coordinates
                )
                representation = (
                    self.compiled_nao_basis_fp32
                    if collocation_policy == "fp32"
                    else self.compiled_nao_basis
                )
                def evaluate_batched(
                    frame_positions_batch: torch.Tensor,
                    frame_coordinates_batch: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    plans = tuple(
                        build_compact_shell_plan(
                            self.template.basis,
                            frame_positions,
                            frame_coordinates,
                            self.nao_compact_cutoffs.to(frame_positions),
                            self.nao_compact_switch_widths.to(frame_positions),
                        )
                        for frame_positions, frame_coordinates in zip(
                            frame_positions_batch,
                            frame_coordinates_batch,
                            strict=True,
                        )
                    )
                    return eval_compact_nao_batch_dense(
                        representation,
                        frame_positions_batch,
                        frame_coordinates_batch,
                        plans,
                    )

                if not self.checkpoint_ao_vjp or not torch.is_grad_enabled():
                    return evaluate_batched(local_positions, local_coordinates)
                from torch.utils.checkpoint import checkpoint

                return checkpoint(
                    evaluate_batched,
                    local_positions,
                    local_coordinates,
                    use_reentrant=False,
                    determinism_check="none",
                )

            def evaluate(
                local_positions: torch.Tensor,
                local_coordinates: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                rows = [
                    self._eval_ao(
                        local_positions[index], local_coordinates[index]
                    )
                    for index in range(local_positions.shape[0])
                ]
                return (
                    torch.stack([row[0] for row in rows]),
                    torch.stack([row[1] for row in rows]),
                )

            if not self.checkpoint_ao_vjp or not torch.is_grad_enabled():
                return evaluate(positions, coordinates)
            from torch.utils.checkpoint import checkpoint

            return checkpoint(
                evaluate,
                positions,
                coordinates,
                use_reentrant=False,
                determinism_check="none",
            )
        if self.ao_backend == "nao_exact":
            from model.nao.eval_reference import eval_nao_and_grad_batch

            return eval_nao_and_grad_batch(
                self.compiled_nao_basis,
                positions,
                coordinates,
            )
        from model.grids.ao import (
            eval_ao_and_grad_batch,
            eval_ao_and_grad_batch_fused_vjp,
        )

        if (
            getattr(self, "inference_fused_ao_vjp", False)
            and torch.is_grad_enabled()
            and (positions.requires_grad or coordinates.requires_grad)
        ):
            return eval_ao_and_grad_batch_fused_vjp(
                self.template.basis,
                positions,
                coordinates,
            )

        if not self.checkpoint_ao_vjp or not torch.is_grad_enabled():
            return eval_ao_and_grad_batch(self.template.basis, positions, coordinates)
        from torch.utils.checkpoint import checkpoint

        def evaluate(
            local_positions: torch.Tensor,
            local_coordinates: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return eval_ao_and_grad_batch(
                self.template.basis,
                local_positions,
                local_coordinates,
            )

        return checkpoint(
            evaluate,
            positions,
            coordinates,
            use_reentrant=False,
            determinism_check="none",
        )

    def _normalize_plan_gate(
        self,
        weights: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Preserve each atom's quadrature mass after a hard point gate."""

        result = torch.zeros_like(weights)
        start = 0
        for size_tensor in self.template.atomic_grid_sizes:
            stop = start + int(size_tensor)
            local_gate = gate[start:stop]
            local_weight = weights[..., start:stop]
            numerator = local_weight.sum(dim=-1, keepdim=True)
            denominator = (local_weight * local_gate).sum(dim=-1, keepdim=True)
            scaled = local_gate * numerator / denominator.clamp_min(1.0e-30)
            result[..., start:stop] = scaled
            start = stop
        return result

    def _apply_point_plan_before_ao(
        self,
        coordinates: torch.Tensor,
        weights: torch.Tensor,
        atomic_weights: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Apply point budgets before AO evaluation and the packed functional call."""

        plan = self.context_integration_plan
        if plan is None:
            return (
                coordinates,
                weights,
                atomic_weights,
                self.template.atomic_grid_sizes,
            )
        from model.pbe_operator.grid_context_split import (
            ContextIntegrationMode,
        )

        integration = plan.integration_gates.to(device=weights.device, dtype=weights.dtype)
        context = plan.context_gates.to(device=weights.device, dtype=weights.dtype)
        integration_scale = self._normalize_plan_gate(weights, integration)
        planned_weights = weights * integration_scale
        if plan.mode is ContextIntegrationMode.Q1_FULL_CONTEXT:
            self.last_point_plan_diagnostics = plan.diagnostics()
            return (
                coordinates,
                planned_weights,
                atomic_weights,
                self.template.atomic_grid_sizes,
            )
        context_scale = self._normalize_plan_gate(atomic_weights, context)
        planned_atomic_weights = atomic_weights * context_scale
        mask = (
            (integration > 0) | (context > 0)
            if plan.mode is ContextIntegrationMode.Q2_CONTEXT_ANCHORS
            else integration > 0
        )
        new_sizes = []
        start = 0
        for size_tensor in self.template.atomic_grid_sizes:
            stop = start + int(size_tensor)
            new_sizes.append(int(mask[start:stop].sum()))
            start = stop
        sizes = torch.as_tensor(
            new_sizes,
            dtype=self.template.atomic_grid_sizes.dtype,
            device=weights.device,
        )
        self.last_point_plan_diagnostics = plan.diagnostics()
        return (
            coordinates[..., mask, :],
            planned_weights[..., mask],
            planned_atomic_weights[..., mask],
            sizes,
        )

    def build_features(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        with self._teacher_density_context(p_alpha, p_beta):
            transport, weights, atomic_weights, diagnostics = (
                self._geometry(positions)
            )
        coordinates, weights, atomic_weights, atomic_grid_sizes = self._apply_point_plan_before_ao(
            transport.coordinates, weights, atomic_weights
        )
        ao, ao_gradient = self._eval_ao(positions, coordinates)
        neural_dtype = module_floating_dtype(self.functional)
        density, gradient, kinetic = _neural_spin_density_features(
            p_alpha,
            p_beta,
            ao,
            ao_gradient,
            neural_dtype=neural_dtype,
        )
        density = density.clamp_min(self.controller.config.density_derivative_floor)
        self.last_transport_grid = transport
        self.last_diagnostics = diagnostics | {
            "minimum_transport_jacobian": (transport.transport_jacobian.min()),
            "maximum_transport_jacobian": (transport.transport_jacobian.max()),
        }
        return {
            "density": density,
            "grad": gradient,
            "kin": kinetic,
            "grid_coords": coordinates,
            "grid_weights": weights,
            # The production transport uses the same pushed-forward
            # single-centre measure in every TP-down contraction.  The
            # historical ``reference`` mode is retained only for explicit
            # hybrid-versus-complete attribution of old checkpoints.
            "atomic_grid_weights": atomic_weights,
            "atomic_grid_sizes": atomic_grid_sizes,
            "coarse_0_atomic_coords": positions,
            "atomic_grid_size_bound_shape": torch.zeros(
                int(atomic_grid_sizes.max()),
                0,
                dtype=torch.long,
                device=positions.device,
            ),
        }

    def build_features_batch(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Build a fixed-topology batch with vectorized controller/AO kernels."""

        if (
            p_alpha.ndim != 3
            or p_beta.shape != p_alpha.shape
            or positions.ndim != 3
            or positions.shape[0] != p_alpha.shape[0]
        ):
            raise ValueError("incompatible batched density/position shapes")
        with self._teacher_density_context(p_alpha, p_beta):
            transports, weights, atomic_weights, diagnostics = (
                self._build_geometry_batch(positions)
            )
        coordinates = torch.stack([transport.coordinates for transport in transports])
        coordinates, weights, atomic_weights, atomic_grid_sizes = self._apply_point_plan_before_ao(
            coordinates, weights, atomic_weights
        )
        neural_dtype = module_floating_dtype(self.functional)
        use_local_density = (
            getattr(self, "ao_backend", None) == "nao_compact"
            and os.environ.get("NAO_LOCAL_DENSITY_FEATURES", "1") == "1"
        )
        if use_local_density:
            from model.nao.grid_batches import (
                contract_density_descriptor_groups_padded,
            )

            local_grids = self._eval_compact_local_grid_batch(
                positions, coordinates
            )
            density_rows = []
            gradient_rows = []
            kinetic_rows = []
            for frame, local_grid in enumerate(local_grids):
                grouped_density = torch.stack(
                    (p_alpha[frame], p_beta[frame])
                ).to(local_grid.values)
                local_density, local_gradient, local_kinetic = (
                    contract_density_descriptor_groups_padded(
                        grouped_density, local_grid
                    )
                )
                density_rows.append(local_density)
                gradient_rows.append(local_gradient.permute(0, 2, 1))
                kinetic_rows.append(local_kinetic)
            density = torch.stack(density_rows).to(neural_dtype)
            gradient = torch.stack(gradient_rows).to(neural_dtype)
            kinetic = torch.stack(kinetic_rows).to(neural_dtype)
        else:
            ao, ao_gradient = self._eval_ao_batch(positions, coordinates)
            density, gradient, kinetic = _neural_spin_density_features(
                p_alpha,
                p_beta,
                ao,
                ao_gradient,
                neural_dtype=neural_dtype,
            )
        density = density.clamp_min(self.controller.config.density_derivative_floor)
        # Preserve the historical single-grid diagnostics contract. The full
        # tuple is retained separately for batched regularization/profiling.
        self.last_transport_grids = tuple(transports)
        self.last_transport_grid = transports[-1]
        self.last_diagnostics = diagnostics
        rows = []
        for batch_index in range(positions.shape[0]):
            rows.append(
                {
                    "density": density[batch_index],
                    "grad": gradient[batch_index],
                    "kin": kinetic[batch_index],
                    "grid_coords": coordinates[batch_index],
                    "grid_weights": weights[batch_index],
                    "atomic_grid_weights": atomic_weights[batch_index],
                    "atomic_grid_sizes": atomic_grid_sizes,
                    "coarse_0_atomic_coords": positions[batch_index],
                    "atomic_grid_size_bound_shape": torch.zeros(
                        int(atomic_grid_sizes.max()),
                        0,
                        dtype=torch.long,
                        device=positions.device,
                    ),
                }
            )
        return rows

    def build_factor_features(
        self,
        factors,
        positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build functional inputs from occupied factors without dense ``P``."""

        transport, weights, atomic_weights, diagnostics = self._geometry(positions)
        coordinates, weights, atomic_weights, atomic_grid_sizes = self._apply_point_plan_before_ao(
            transport.coordinates, weights, atomic_weights
        )
        ao, ao_gradient = self._eval_ao(positions, coordinates)
        work_dtype = module_floating_dtype(self.functional)
        density, gradient, kinetic = _factor_spin_density_features(
            factors,
            ao.to(work_dtype),
            ao_gradient.to(work_dtype),
        )
        density = density.clamp_min(self.controller.config.density_derivative_floor)
        self.last_transport_grid = transport
        self.last_diagnostics = diagnostics | {
            "minimum_transport_jacobian": (transport.transport_jacobian.min()),
            "maximum_transport_jacobian": (transport.transport_jacobian.max()),
        }
        return {
            "density": density,
            "grad": gradient,
            "kin": kinetic,
            "grid_coords": coordinates,
            "grid_weights": weights,
            "atomic_grid_weights": atomic_weights,
            "atomic_grid_sizes": atomic_grid_sizes,
            "coarse_0_atomic_coords": positions,
            "atomic_grid_size_bound_shape": torch.zeros(
                int(atomic_grid_sizes.max()),
                0,
                dtype=torch.long,
                device=positions.device,
            ),
        }

    @staticmethod
    def _concatenate_factor_features(
        feature_batch: list[dict[str, torch.Tensor]],
    ) -> tuple[dict[str, torch.Tensor], tuple[int, ...]]:
        """Pack independent molecules into one functional fine/atom call."""

        if not feature_batch:
            raise ValueError("factor feature batch cannot be empty")
        point_counts = tuple(int(features["grid_coords"].shape[0]) for features in feature_batch)
        maximum_grid_size = max(
            int(features["atomic_grid_size_bound_shape"].shape[0]) for features in feature_batch
        )
        first = feature_batch[0]
        return (
            {
                "density": torch.cat(
                    [features["density"] for features in feature_batch],
                    dim=-1,
                ),
                "grad": torch.cat(
                    [features["grad"] for features in feature_batch],
                    dim=-1,
                ),
                "kin": torch.cat(
                    [features["kin"] for features in feature_batch],
                    dim=-1,
                ),
                "grid_coords": torch.cat(
                    [features["grid_coords"] for features in feature_batch],
                    dim=0,
                ),
                "grid_weights": torch.cat(
                    [features["grid_weights"] for features in feature_batch],
                    dim=0,
                ),
                "atomic_grid_weights": torch.cat(
                    [features["atomic_grid_weights"] for features in feature_batch],
                    dim=0,
                ),
                "atomic_grid_sizes": torch.cat(
                    [
                        torch.as_tensor(
                            features["atomic_grid_sizes"],
                            dtype=torch.long,
                            device=first["grid_coords"].device,
                        )
                        for features in feature_batch
                    ],
                    dim=0,
                ),
                "coarse_0_atomic_coords": torch.cat(
                    [features["coarse_0_atomic_coords"] for features in feature_batch],
                    dim=0,
                ),
                "atomic_grid_size_bound_shape": torch.zeros(
                    maximum_grid_size,
                    0,
                    dtype=torch.long,
                    device=first["grid_coords"].device,
                ),
            },
            point_counts,
        )

    def xc_energy_from_factors_at_positions(
        self,
        factors,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the adaptive XC scalar directly from occupied factors."""

        features = self.build_factor_features(factors, positions)
        grid_energy = self.functional.get_exc(features)
        return self._add_geometry_residual(
            grid_energy,
            self.last_diagnostics,
        )

    def xc_energies_from_factor_batch(
        self,
        factors_batch,
        positions_batch,
    ) -> torch.Tensor:
        """Evaluate a homogeneous/ragged molecular microbatch in one functional call.

        The functional communicates fine-grid information only through each
        point's parent atom.  Concatenating atomic grids from independent
        molecules therefore preserves exact independence while amortizing the
        functional's per-atom work over the complete microbatch.
        """

        if len(factors_batch) != len(positions_batch):
            raise ValueError("factor and position batches must have equal size")
        feature_batch = []
        residual_batch = []
        for factors, positions in zip(
            factors_batch,
            positions_batch,
            strict=True,
        ):
            feature_batch.append(
                self.build_factor_features(factors, positions)
            )
            residual = (self.last_diagnostics or {}).get(
                "geometry_residual_energy"
            )
            if residual is None:
                residual = positions.new_zeros(())
            residual_batch.append(residual)
        packed, point_counts = self._concatenate_factor_features(feature_batch)
        energy_density = self.functional.get_exc_density(packed)
        grid_energy = weighted_segment_sum(
            energy_density,
            packed["grid_weights"],
            point_counts,
            dtype=packed["grid_weights"].dtype,
        )
        return grid_energy + torch.stack(residual_batch).to(grid_energy)

    def xc_energies_from_batch(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate homogeneous dense-density frames in one functional call."""

        if self._reference_center_p_alpha is not None:
            # Build the geometry/AO boundary once.  The physical, reference,
            # and reference-directional energies then share precisely the
            # same moving grid and AO representation, which is required for
            # a conservative centered force.
            prepared = self.prepare_density_batch(
                positions,
                detach_geometry=False,
                controller_p_alpha=p_alpha,
                controller_p_beta=p_beta,
            )
            return self.xc_energies_from_prepared_batch(
                p_alpha,
                p_beta,
                prepared,
            )

        feature_batch = self.build_features_batch(p_alpha, p_beta, positions)
        packed, point_counts = self._concatenate_factor_features(feature_batch)
        energy_density = self.functional.get_exc_density(packed)
        grid_energy = weighted_segment_sum(
            energy_density,
            packed["grid_weights"],
            point_counts,
            dtype=packed["grid_weights"].dtype,
        )
        return self._add_geometry_residual(
            grid_energy,
            self.last_diagnostics,
        )

    def exact_force_loss_vjp_scalar(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
        force_cotangent: torch.Tensor,
        *,
        scale: float = 1.0,
        additional_geometry_loss: (
            Callable[[PreparedGridBatch], torch.Tensor] | None
        ) = None,
    ) -> torch.Tensor:
        """Return the exact full force-loss VJP as a bounded scalar graph.

        ``force_cotangent`` is the complete detached derivative of the scalar
        force objective with respect to ``-dE/dR``; it is not a stochastic
        direction or a finite-difference probe.  The method factors the exact
        mixed derivative at the final molecular point/weight boundary:

        1. build the learned grid and its geometry JVP;
        2. differentiate the compact AO/XC physics with those final grid
           values detached;
        3. transpose only the resulting minimal point/weight cotangents back
           through the controller.

        Consequently the AO/XC higher-order graph and Equiformer saved
        activations are never resident in the same autograd tape.  Calling
        ``backward`` on the returned scalar accumulates the controller
        parameter gradient of the complete force objective.
        """

        profile_events = None
        fine_profile_events = None
        if os.environ.get("NAO_PROFILE_EXACT_SPLIT", "0") == "1" and positions.is_cuda:
            profile_events = [
                torch.cuda.Event(enable_timing=True) for _ in range(6)
            ]
            fine_profile_events = [
                torch.cuda.Event(enable_timing=True) for _ in range(4)
            ]
            profile_events[0].record()
        if (
            positions.ndim != 3
            or force_cotangent.shape != positions.shape
            or p_alpha.ndim != 3
            or p_beta.shape != p_alpha.shape
            or p_alpha.shape[0] != positions.shape[0]
        ):
            raise ValueError("incompatible exact force-VJP batch shapes")
        direction = force_cotangent.detach() * float(scale)
        live_positions = positions.detach().requires_grad_(True)
        raw_controller_boundary = os.environ.get(
            "NAO_EXACT_SPLIT_RAW_CONTROLLER_BOUNDARY", "0"
        ) == "1"
        rematerialize_controller = os.environ.get(
            "NAO_EXACT_SPLIT_REMATERIALIZE_CONTROLLER", "0"
        ) == "1"
        configured_cache_release = os.environ.get(
            "NAO_EXACT_SPLIT_EMPTY_CACHE"
        )
        if configured_cache_release is None:
            # ``empty_cache`` was essential to make the original dense WC30
            # graph fit, but costs roughly 70 ms per call on the 5090.  Local
            # B2/B3 aspirin has ample headroom and should retain allocator
            # segments.  Keep automatic safety for genuinely large per-frame
            # grids; callers may force either policy for qualification.
            release_cuda_cache = int(self.template.raw_weights.numel()) >= 30_000
        else:
            release_cuda_cache = configured_cache_release == "1"
        split_becke_measure = os.environ.get(
            "NAO_EXACT_SPLIT_BECKE_MEASURE", "0"
        ) == "1"
        # The explicit first jet and compiled mixed transpose are qualified
        # for the CUDA split-Becke boundary, including vectorized B4 force,
        # OV, and low-VV cotangents.  Explicit environment overrides retain
        # the torch.func authority for audit and CPU paths.
        explicit_becke_jvp = os.environ.get(
            "NAO_EXPLICIT_BECKE_JVP",
            "1" if split_becke_measure and positions.is_cuda else "0",
        ) == "1"
        compiled_becke_transpose = os.environ.get(
            "NAO_COMPILED_BECKE_MIXED_TRANSPOSE",
            "1"
            if split_becke_measure and positions.is_cuda and explicit_becke_jvp
            else "0",
        ) == "1"
        # The split transpose used to default to 2k points.  That is safe, but
        # creates dozens of independent JVP/VJP tapes for a W30 grid and makes
        # Python/autograd lifecycle dominate the exact update.  Select a much
        # larger bounded block on high-memory accelerators; callers can still
        # override this for unusual controller footprints.  On a 32 GiB 5090,
        # 32768 is the measured safe point (a full 54k block is not).
        configured_becke_block = os.environ.get(
            "NAO_EXACT_SPLIT_BECKE_POINT_BLOCK"
        )
        accelerator_memory = 0
        if positions.is_cuda:
            accelerator_memory = torch.cuda.get_device_properties(
                positions.device
            ).total_memory
        if configured_becke_block is None:
            if accelerator_memory >= 30 * (1024**3):
                becke_point_block = 32768
            elif accelerator_memory >= 20 * (1024**3):
                becke_point_block = 8192
            else:
                becke_point_block = 2048
        else:
            becke_point_block = int(configured_becke_block)
        configured_becke_work = os.environ.get(
            "NAO_BECKE_MAXIMUM_WORK_ENTRIES"
        )
        if configured_becke_work is None:
            if positions.is_cuda and accelerator_memory >= 30 * (1024**3):
                becke_maximum_work = 12_000_000
            elif positions.is_cuda and accelerator_memory >= 20 * (1024**3):
                becke_maximum_work = 3_000_000
            else:
                becke_maximum_work = 750_000
        else:
            becke_maximum_work = int(configured_becke_work)
        if split_becke_measure and not raw_controller_boundary:
            raise ValueError(
                "split Becke measure requires the raw controller boundary"
            )
        if becke_point_block < 1:
            raise ValueError("Becke point block must be positive")
        if becke_maximum_work < 1:
            raise ValueError("Becke maximum work entries must be positive")
        raw_geometry_metadata: dict[str, bool] = {}

        def geometry_function(value: torch.Tensor):
            if raw_controller_boundary:
                physical_dtype = require_physical_dtype(
                    "nuclear positions", value
                )
                coordinates, controller_atomic_weights, diagnostics = (
                    self.controller(value, self.template)
                )
                coordinates = coordinates.to(dtype=physical_dtype)
                controller_atomic_weights = controller_atomic_weights.to(
                    dtype=physical_dtype
                )
                diagnostics = {
                    name: (
                        item.to(dtype=physical_dtype)
                        if torch.is_tensor(item) and item.is_floating_point()
                        else item
                    )
                    for name, item in diagnostics.items()
                }
                radial = diagnostics["radial_jacobian"]
                angular = diagnostics.get("angular_jacobian")
                if angular is None:
                    angular = torch.ones_like(radial)
                multiplier = diagnostics["atomic_measure_multiplier"]
                raw_multiplier = diagnostics.get(
                    "raw_atomic_measure_multiplier"
                )
                symmetry_multiplier = diagnostics.get(
                    "symmetry_operator_multiplier"
                )
                raw_geometry_metadata["has_raw_multiplier"] = (
                    raw_multiplier is not None
                )
                raw_geometry_metadata["has_symmetry_multiplier"] = (
                    symmetry_multiplier is not None
                )
                if raw_multiplier is not None and symmetry_multiplier is not None:
                    raise RuntimeError(
                        "the raw split boundary does not combine learned XC "
                        "reweighting with symmetry-operator averaging"
                    )
                if symmetry_multiplier is not None:
                    raw_multiplier = symmetry_multiplier
                elif raw_multiplier is None:
                    raw_multiplier = torch.ones_like(multiplier)
                raw_geometry_metadata["has_native_atomic_weights"] = (
                    "native_atomic_weights" in diagnostics
                )
                residual = diagnostics.get("geometry_residual_energy")
                if residual is None:
                    residual = value.new_zeros((positions.shape[0],))
                else:
                    residual = residual.reshape(positions.shape[0])
                return (
                    coordinates,
                    controller_atomic_weights,
                    radial,
                    angular,
                    multiplier,
                    raw_multiplier,
                    residual,
                )
            transports, local_weights, local_atomic_weights, diagnostics = (
                self._build_geometry_batch(value)
            )
            local_coordinates = torch.stack(
                [transport.coordinates for transport in transports]
            )
            local_residual = diagnostics.get("geometry_residual_energy")
            if local_residual is None:
                local_residual = value.new_zeros((positions.shape[0],))
            else:
                local_residual = local_residual.reshape(positions.shape[0])
            return (
                local_coordinates,
                local_weights,
                local_atomic_weights,
                local_residual,
            )

        def finalize_raw_geometry(
            nuclear_positions: torch.Tensor,
            raw_outputs: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            (
                raw_coordinates,
                controller_atomic_weights,
                radial,
                angular,
                multiplier,
                raw_multiplier,
                residual,
            ) = raw_outputs
            final_weights = []
            final_atomic_weights = []
            for batch_index in range(nuclear_positions.shape[0]):
                transport = assemble_transport_grid(
                    self.template,
                    nuclear_positions[batch_index],
                    raw_coordinates[batch_index],
                    radial_jacobian=radial[batch_index],
                    angular_jacobian=angular[batch_index],
                    atomic_weights=(
                        controller_atomic_weights[batch_index]
                        if raw_geometry_metadata.get(
                            "has_native_atomic_weights", False
                        )
                        else None
                    ),
                    measure_mode=self.measure_mode,
                )
                local_multiplier = multiplier[batch_index]
                if raw_geometry_metadata.get("has_raw_multiplier", False):
                    local_multiplier = self._normalize_xc_measure_multiplier(
                        transport.grid_weights,
                        raw_multiplier[batch_index],
                    )
                symmetry_multiplier = (
                    raw_multiplier[batch_index]
                    if raw_geometry_metadata.get(
                        "has_symmetry_multiplier", False
                    )
                    else torch.ones_like(transport.grid_weights)
                )
                local_weights = (
                    transport.grid_weights
                    * local_multiplier
                    * symmetry_multiplier
                )
                if self.fixed_block_multipliers.numel():
                    normalized = normalize_transport_block_multipliers(
                        local_weights,
                        self.fixed_block_multipliers,
                        self.template.point_blocks,
                        self.template.block_atoms,
                        len(self.template.atomic_numbers),
                    )
                    local_weights = local_weights * normalized[
                        self.template.point_blocks
                    ]
                final_weights.append(local_weights)
                final_atomic_weights.append(
                    (
                        transport.reference_atomic_weights
                        if self.atomic_measure_mode == "reference"
                        else transport.pushed_atomic_weights
                    )
                    * symmetry_multiplier
                )
            return (
                raw_coordinates,
                torch.stack(final_weights),
                torch.stack(final_atomic_weights),
                residual,
            )

        def finalize_raw_geometry_slice(
            nuclear_positions: torch.Tensor,
            raw_outputs: tuple[torch.Tensor, ...],
            start: int,
            stop: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Exact point-local transport/Becke map for bounded adjoints."""

            if self.fixed_block_multipliers.numel() or raw_geometry_metadata.get(
                "has_raw_multiplier", False
            ):
                raise RuntimeError(
                    "point-blocked Becke currently requires point-local "
                    "measure multipliers"
                )
            (
                raw_coordinates,
                controller_atomic_weights,
                radial,
                angular,
                multiplier,
                raw_multiplier,
                _residual,
            ) = raw_outputs
            inputs_are_local = raw_coordinates.shape[1] == (stop - start)
            local_start = 0 if inputs_are_local else start
            local_stop = (stop - start) if inputs_are_local else stop
            parents = self.template.parent_atoms[start:stop]
            raw_reference_weights = self.template.raw_weights[start:stop]
            local_coordinates = raw_coordinates[:, local_start:local_stop]
            local_weights = []
            local_atomic_weights = []
            cutoff_angstrom = float(
                os.environ.get("NAO_LOCAL_BECKE_CUTOFF_ANGSTROM", "0")
            )
            if cutoff_angstrom <= 0.0:
                raise RuntimeError(
                    "point-blocked Becke requires an explicit local cutoff"
                )
            for batch_index in range(nuclear_positions.shape[0]):
                partition = becke_partition_weights_radius(
                    local_coordinates[batch_index],
                    nuclear_positions[batch_index],
                    parents,
                    self.template.a_matrix,
                    cutoff_bohr=cutoff_angstrom / 0.529177210903,
                    maximum_work_entries=becke_maximum_work,
                    static_topology_key=(start, stop, batch_index),
                    checkpoint_derivatives=(
                        os.environ.get(
                            "NAO_BECKE_CHECKPOINT_DERIVATIVES", "1"
                        )
                        == "1"
                    ),
                )
                jacobian = (
                    radial[batch_index, local_start:local_stop]
                    * angular[batch_index, local_start:local_stop]
                )
                if self.measure_mode == "sampling":
                    pushed = raw_reference_weights
                elif raw_geometry_metadata.get(
                    "has_native_atomic_weights", False
                ):
                    pushed = (
                        controller_atomic_weights[
                            batch_index, local_start:local_stop
                        ]
                        * angular[batch_index, local_start:local_stop]
                    )
                else:
                    pushed = raw_reference_weights * jacobian
                local_weights.append(
                    pushed
                    * partition
                    * multiplier[batch_index, local_start:local_stop]
                    * (
                        raw_multiplier[
                            batch_index, local_start:local_stop
                        ]
                        if raw_geometry_metadata.get(
                            "has_symmetry_multiplier", False
                        )
                        else 1.0
                    )
                )
                symmetry_multiplier = (
                    raw_multiplier[batch_index, local_start:local_stop]
                    if raw_geometry_metadata.get(
                        "has_symmetry_multiplier", False
                    )
                    else torch.ones_like(raw_reference_weights)
                )
                local_atomic_weights.append(
                    (
                        raw_reference_weights
                        if self.atomic_measure_mode == "reference"
                        else pushed
                    )
                    * symmetry_multiplier
                )
            return (
                local_coordinates,
                torch.stack(local_weights),
                torch.stack(local_atomic_weights),
            )

        def finalize_raw_geometry_slice_directional(
            nuclear_positions: torch.Tensor,
            raw_outputs: tuple[torch.Tensor, ...],
            nuclear_direction: torch.Tensor,
            raw_tangents: tuple[torch.Tensor, ...],
            start: int,
            stop: int,
        ):
            """Explicit exact value/JVP for the point-local Becke measure."""

            if self.fixed_block_multipliers.numel() or raw_geometry_metadata.get(
                "has_raw_multiplier", False
            ):
                raise RuntimeError(
                    "explicit Becke JVP requires point-local measure multipliers"
                )
            (
                raw_coordinates,
                controller_atomic_weights,
                radial,
                angular,
                multiplier,
                raw_multiplier,
                _residual,
            ) = raw_outputs
            (
                coordinate_dot,
                controller_atomic_weights_dot,
                radial_dot,
                angular_dot,
                multiplier_dot,
                raw_multiplier_dot,
                _residual_dot,
            ) = raw_tangents
            inputs_are_local = raw_coordinates.shape[1] == (stop - start)
            local_start = 0 if inputs_are_local else start
            local_stop = (stop - start) if inputs_are_local else stop
            parents = self.template.parent_atoms[start:stop]
            raw_reference_weights = self.template.raw_weights[start:stop]
            local_coordinates = raw_coordinates[:, local_start:local_stop]
            local_coordinate_dot = coordinate_dot[:, local_start:local_stop]
            cutoff_angstrom = float(
                os.environ.get("NAO_LOCAL_BECKE_CUTOFF_ANGSTROM", "0")
            )
            if cutoff_angstrom <= 0.0:
                raise RuntimeError(
                    "explicit Becke JVP requires an explicit local cutoff"
                )
            local_weights = []
            local_weight_dots = []
            local_atomic_weights = []
            local_atomic_weight_dots = []
            for batch_index in range(nuclear_positions.shape[0]):
                use_compiled_first_jet = (
                    os.environ.get("NAO_COMPILED_BECKE_FIRST_JET", "0") == "1"
                    and local_coordinates.is_cuda
                    # The compiled primal/JVP is currently the detached
                    # forward half of the boundary.  The mixed transpose keeps
                    # using the differentiable Torch authority until its
                    # analytic CUDA rule is qualified.
                    and not any(
                        value.requires_grad
                        for value in (
                            local_coordinates,
                            nuclear_positions,
                            local_coordinate_dot,
                            nuclear_direction,
                        )
                    )
                )
                if use_compiled_first_jet:
                    from model.grids.becke import (
                        becke_radius_candidate_buckets,
                    )
                    from model.nao.eval_cuda import (
                        radius_becke_first_jet_cuda,
                    )

                    frame_coordinates = local_coordinates[batch_index]
                    frame_coordinate_dot = local_coordinate_dot[batch_index]
                    partition = frame_coordinates.new_empty(len(frame_coordinates))
                    partition_dot = frame_coordinates.new_empty(len(frame_coordinates))
                    candidate_plan = becke_radius_candidate_buckets(
                        frame_coordinates,
                        nuclear_positions[batch_index],
                        parents,
                        cutoff_bohr=cutoff_angstrom / 0.529177210903,
                        maximum_work_entries=becke_maximum_work,
                    )
                    if any(
                        int(candidates.shape[1]) > 32
                        for _rows, candidates, _valid, _chunk in candidate_plan
                    ):
                        partition, partition_dot = (
                            becke_partition_weights_radius_directional(
                                frame_coordinates,
                                nuclear_positions[batch_index],
                                frame_coordinate_dot,
                                nuclear_direction[batch_index],
                                parents,
                                self.template.a_matrix,
                                cutoff_bohr=cutoff_angstrom / 0.529177210903,
                                maximum_work_entries=becke_maximum_work,
                            )
                        )
                    else:
                        for rows, candidates, valid, _chunk_points in candidate_plan:
                            local_partition, local_partition_dot = (
                                radius_becke_first_jet_cuda(
                                    frame_coordinates.index_select(0, rows),
                                    nuclear_positions[batch_index],
                                    frame_coordinate_dot.index_select(0, rows),
                                    nuclear_direction[batch_index],
                                    candidates,
                                    valid,
                                    self.template.a_matrix,
                                )
                            )
                            partition.index_copy_(0, rows, local_partition)
                            partition_dot.index_copy_(0, rows, local_partition_dot)
                else:
                    partition, partition_dot = (
                        becke_partition_weights_radius_directional(
                            local_coordinates[batch_index],
                            nuclear_positions[batch_index],
                            local_coordinate_dot[batch_index],
                            nuclear_direction[batch_index],
                            parents,
                            self.template.a_matrix,
                            cutoff_bohr=cutoff_angstrom / 0.529177210903,
                            maximum_work_entries=becke_maximum_work,
                        )
                    )
                radial_local = radial[batch_index, local_start:local_stop]
                angular_local = angular[batch_index, local_start:local_stop]
                radial_local_dot = radial_dot[
                    batch_index, local_start:local_stop
                ]
                angular_local_dot = angular_dot[
                    batch_index, local_start:local_stop
                ]
                if self.measure_mode == "sampling":
                    pushed = raw_reference_weights
                    pushed_dot = torch.zeros_like(pushed)
                elif raw_geometry_metadata.get(
                    "has_native_atomic_weights", False
                ):
                    controller_weight = controller_atomic_weights[
                        batch_index, local_start:local_stop
                    ]
                    controller_weight_dot = controller_atomic_weights_dot[
                        batch_index, local_start:local_stop
                    ]
                    pushed = controller_weight * angular_local
                    pushed_dot = (
                        controller_weight_dot * angular_local
                        + controller_weight * angular_local_dot
                    )
                else:
                    jacobian = radial_local * angular_local
                    jacobian_dot = (
                        radial_local_dot * angular_local
                        + radial_local * angular_local_dot
                    )
                    pushed = raw_reference_weights * jacobian
                    pushed_dot = raw_reference_weights * jacobian_dot
                local_multiplier = multiplier[
                    batch_index, local_start:local_stop
                ]
                local_multiplier_dot = multiplier_dot[
                    batch_index, local_start:local_stop
                ]
                symmetry_multiplier = (
                    raw_multiplier[batch_index, local_start:local_stop]
                    if raw_geometry_metadata.get(
                        "has_symmetry_multiplier", False
                    )
                    else torch.ones_like(raw_reference_weights)
                )
                symmetry_multiplier_dot = (
                    raw_multiplier_dot[
                        batch_index, local_start:local_stop
                    ]
                    if raw_geometry_metadata.get(
                        "has_symmetry_multiplier", False
                    )
                    else torch.zeros_like(raw_reference_weights)
                )
                weight = (
                    pushed
                    * partition
                    * local_multiplier
                    * symmetry_multiplier
                )
                weight_dot = (
                    (
                        pushed_dot * partition * local_multiplier
                        + pushed * partition_dot * local_multiplier
                        + pushed * partition * local_multiplier_dot
                    )
                    * symmetry_multiplier
                    + pushed
                    * partition
                    * local_multiplier
                    * symmetry_multiplier_dot
                )
                local_weights.append(weight)
                local_weight_dots.append(weight_dot)
                if self.atomic_measure_mode == "reference":
                    local_atomic_weights.append(
                        raw_reference_weights * symmetry_multiplier
                    )
                    local_atomic_weight_dots.append(
                        raw_reference_weights * symmetry_multiplier_dot
                    )
                else:
                    local_atomic_weights.append(
                        pushed * symmetry_multiplier
                    )
                    local_atomic_weight_dots.append(
                        pushed_dot * symmetry_multiplier
                        + pushed * symmetry_multiplier_dot
                    )
            outputs = (
                local_coordinates,
                torch.stack(local_weights),
                torch.stack(local_atomic_weights),
            )
            tangents = (
                local_coordinate_dot,
                torch.stack(local_weight_dots),
                torch.stack(local_atomic_weight_dots),
            )
            return outputs, tangents

        controller_geometry_mode = os.environ.get(
            "NAO_CONTROLLER_GEOMETRY_MODE", "reverse"
        )

        @contextmanager
        def saved_controller_tensors():
            """Default no-op storage policy for forward-mode rematerialization."""

            yield

        if controller_geometry_mode == "forward":
            geometry_outputs, geometry_tangents = torch.func.jvp(
                geometry_function,
                (live_positions,),
                (direction,),
            )
            if profile_events is not None:
                profile_events[1].record()
                profile_events[2].record()
        elif controller_geometry_mode == "reverse":
            saved_tensor_dtype = os.environ.get(
                "NAO_CONTROLLER_SAVED_TENSOR_DTYPE", "fp32"
            ).lower()
            saved_tensor_minimum = int(
                os.environ.get(
                    "NAO_CONTROLLER_SAVED_TENSOR_MINIMUM_ELEMENTS", "16384"
                )
            )
            if saved_tensor_dtype not in {"fp32", "fp16", "bf16"}:
                raise ValueError(
                    "NAO_CONTROLLER_SAVED_TENSOR_DTYPE must be fp32, fp16, "
                    "or bf16"
                )

            @contextmanager
            def saved_controller_tensors():
                if saved_tensor_dtype == "fp32":
                    yield
                    return
                storage_dtype = (
                    torch.float16
                    if saved_tensor_dtype == "fp16"
                    else torch.bfloat16
                )

                def pack(tensor: torch.Tensor):
                    compress = (
                        tensor.is_cuda
                        and tensor.dtype == torch.float32
                        and tensor.numel() >= saved_tensor_minimum
                    )
                    return (
                        tensor.to(dtype=storage_dtype) if compress else tensor,
                        compress,
                    )

                def unpack(payload):
                    tensor, compressed = payload
                    return tensor.to(dtype=torch.float32) if compressed else tensor

                with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                    yield

            # Saved-tensor compression changes storage precision only.  Every
            # primal, VJP, and mixed-derivative operation still executes in
            # FP32 and retains the complete (non-stochastic) force cotangent.
            # This bounds the l=6 controller tape without CPU offload.
            with saved_controller_tensors():
                geometry_outputs = geometry_function(live_positions)
                if profile_events is not None:
                    profile_events[1].record()
                probes = tuple(
                    torch.zeros_like(value, requires_grad=True)
                    for value in geometry_outputs
                )
                probe_scalar = sum(
                    torch.sum(value * probe)
                    for value, probe in zip(
                        geometry_outputs, probes, strict=True
                    )
                )
                (position_vjp,) = torch.autograd.grad(
                    probe_scalar,
                    live_positions,
                    create_graph=True,
                )
                geometry_tangents = torch.autograd.grad(
                    torch.sum(position_vjp * direction),
                    probes,
                    create_graph=True,
                    allow_unused=True,
                )
                geometry_tangents = tuple(
                    torch.zeros_like(value) if tangent is None else tangent
                    for value, tangent in zip(
                        geometry_outputs, geometry_tangents, strict=True
                    )
                )
        else:
            raise ValueError(
                "unknown NAO_CONTROLLER_GEOMETRY_MODE="
                f"{controller_geometry_mode!r}"
            )
        if profile_events is not None:
            profile_events[2].record()
        if rematerialize_controller:
            # Physics needs only numerical point/weight primals and geometry
            # tangents.  Drop the first controller tape before constructing
            # the large exact NAO/Becke mixed-derivative graph; a fresh
            # controller tape is built after its compact cotangents are known.
            geometry_outputs = tuple(
                value.detach() for value in geometry_outputs
            )
            geometry_tangents = tuple(
                value.detach() for value in geometry_tangents
            )
            if controller_geometry_mode == "reverse":
                # These local reverse-mode probes retain the complete first
                # controller tape even after the public outputs above have
                # been detached.  Keeping them alive defeats rematerialization
                # and makes the controller and NAO/XC tapes overlap.
                del probes, probe_scalar, position_vjp
            if (
                release_cuda_cache
                and positions.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.cuda.empty_cache()
        controller_outputs = geometry_outputs
        controller_tangents = geometry_tangents
        if split_becke_measure:
            finalized_outputs: list[torch.Tensor] | None = None
            finalized_tangents: list[torch.Tensor] | None = None
            total_points = int(controller_outputs[0].shape[1])
            for start in range(0, total_points, becke_point_block):
                stop = min(total_points, start + becke_point_block)

                def local_measure(*values):
                    return finalize_raw_geometry_slice(
                        values[0], tuple(values[1:]), start, stop
                    )

                # The explicit directional implementation remains an experimental
                # authority/benchmark path.  Large-system controller cotangents can
                # contain exact zero partition factors, for which its product-rule
                # reconstruction is not yet numerically robust.
                if explicit_becke_jvp:
                    local_outputs, local_tangents = (
                        finalize_raw_geometry_slice_directional(
                            positions,
                            controller_outputs,
                            direction,
                            controller_tangents,
                            start,
                            stop,
                        )
                    )
                else:
                    local_outputs, local_tangents = torch.func.jvp(
                        local_measure,
                        (positions, *controller_outputs),
                        (direction, *controller_tangents),
                    )
                if finalized_outputs is None:
                    finalized_outputs = [
                        value.new_empty(
                            (value.shape[0], total_points, *value.shape[2:])
                        )
                        for value in local_outputs
                    ]
                    finalized_tangents = [
                        value.new_empty(
                            (value.shape[0], total_points, *value.shape[2:])
                        )
                        for value in local_tangents
                    ]
                assert finalized_tangents is not None
                for destination, value in zip(
                    finalized_outputs, local_outputs, strict=True
                ):
                    destination[:, start:stop].copy_(value.detach())
                for destination, value in zip(
                    finalized_tangents, local_tangents, strict=True
                ):
                    destination[:, start:stop].copy_(value.detach())
                del local_outputs, local_tangents
            assert finalized_outputs is not None
            assert finalized_tangents is not None
            geometry_for_physics = (
                *finalized_outputs,
                controller_outputs[-1].detach(),
            )
            tangents_for_physics = (
                *finalized_tangents,
                controller_tangents[-1].detach(),
            )
            del finalized_outputs, finalized_tangents
        else:
            geometry_for_physics = controller_outputs
            tangents_for_physics = controller_tangents
        physics_outputs = tuple(
            value.detach().requires_grad_(True)
            for value in geometry_for_physics
        )
        physics_tangents = tuple(
            value.detach().requires_grad_(True)
            for value in tangents_for_physics
        )
        point_counts = (
            int(geometry_outputs[0].shape[1]),
        ) * int(positions.shape[0])
        atomic_grid_sizes = self.template.atomic_grid_sizes

        tiled_force_static = None
        if (
            self.ao_backend == "nao_compact"
            and os.environ.get("NAO_TILED_FORCE_DENSITY", "0") == "1"
        ):
            from model.nao.compact import build_compact_shell_plan, eval_compact_nao
            from model.nao.grid_batches import (
                build_padded_local_grid_batches,
                compile_padded_local_grid_topology,
            )

            static_positions = positions.detach()
            static_coordinates = physics_outputs[0].detach()
            collocation_policy = os.environ.get(
                "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
            ).lower()
            if collocation_policy == "fp32":
                static_positions = static_positions.float()
                static_coordinates = static_coordinates.float()
                static_representation = self.compiled_nao_basis_fp32
            else:
                static_representation = self.compiled_nao_basis
            tile_points = int(
                os.environ.get("NAO_TRAIN_DENSITY_TILE_POINTS", "256")
            )
            static_key = (
                tuple(static_positions.shape),
                tuple(static_coordinates.shape),
                static_coordinates.device.type,
                static_coordinates.device.index,
                collocation_policy,
                tile_points,
            )
            persist_static = os.environ.get(
                "NAO_TILED_STATIC_TOPOLOGY_CACHE", "0"
            ) == "1"
            static_cache = (
                getattr(self, "_tiled_force_static_cache", None)
                if persist_static
                else None
            )
            if static_cache is not None and static_cache[0] == static_key:
                tiled_force_static = static_cache[1]
            else:
                if (
                    static_coordinates.is_cuda
                    and torch.cuda.is_current_stream_capturing()
                ):
                    raise RuntimeError(
                        "tiled force topology must be warmed before CUDA capture"
                    )
                static_rows = []
                for frame_positions, frame_coordinates in zip(
                    static_positions, static_coordinates, strict=True
                ):
                    static_shell_plan = build_compact_shell_plan(
                        self.template.basis,
                        frame_positions,
                        frame_coordinates,
                        self.nao_compact_cutoffs.to(frame_positions),
                        self.nao_compact_switch_widths.to(frame_positions),
                    )
                    static_blocks = eval_compact_nao(
                        static_representation,
                        frame_positions,
                        frame_coordinates,
                        static_shell_plan,
                    )
                    static_padded = build_padded_local_grid_batches(
                        self.template.basis,
                        static_blocks,
                        frame_coordinates,
                        batch_size=tile_points,
                        spatial_sort=True,
                    )
                    static_rows.append(
                        (
                            static_representation,
                            static_shell_plan,
                            compile_padded_local_grid_topology(
                                self.template.basis,
                                static_blocks,
                                static_padded,
                            ),
                        )
                    )
                tiled_force_static = tuple(static_rows)
                if persist_static:
                    self._tiled_force_static_cache = (
                        static_key,
                        tiled_force_static,
                    )

        def physics_bundle(
            nuclear_positions,
            *geometry_values,
        ):
            if raw_controller_boundary and not split_becke_measure:
                (
                    grid_coordinates,
                    grid_weights,
                    grid_atomic_weights,
                    residual_energy,
                ) = finalize_raw_geometry(
                    nuclear_positions, geometry_values
                )
            else:
                (
                    grid_coordinates,
                    grid_weights,
                    grid_atomic_weights,
                    residual_energy,
                ) = geometry_values
            tiled_force_density = (
                self.ao_backend == "nao_compact"
                and os.environ.get("NAO_TILED_FORCE_DENSITY", "0") == "1"
            )
            if tiled_force_density:
                from model.nao.compact import eval_compact_nao
                from model.nao.grid_batches import (
                    materialize_padded_local_grid_batches,
                )
                collocation_policy = os.environ.get(
                    "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
                ).lower()
                assert tiled_force_static is not None
                local_grids = []
                for frame_positions, frame_coordinates, static_row in zip(
                    nuclear_positions,
                    grid_coordinates,
                    tiled_force_static,
                    strict=True,
                ):
                    if collocation_policy == "fp32":
                        frame_positions = frame_positions.float()
                        frame_coordinates = frame_coordinates.float()
                    representation, shell_plan, topology = static_row
                    blocks = eval_compact_nao(
                        representation,
                        frame_positions,
                        frame_coordinates,
                        shell_plan,
                    )
                    local_grids.append(
                        materialize_padded_local_grid_batches(blocks, topology)
                    )
                local_grids = tuple(local_grids)
                # The split Fock lane rematerializes its own dense endpoint.
                # Return allocation-free sentinels to preserve the bundle
                # signature without discarding locality in the force graph.
                ao = grid_coordinates.new_empty((len(local_grids), 0, 0))
                ao_gradient = grid_coordinates.new_empty(
                    (len(local_grids), 3, 0, 0)
                )
                prepared = PreparedGridBatch(
                    ao=ao,
                    ao_gradient=ao_gradient,
                    coordinates=grid_coordinates,
                    grid_weights=grid_weights,
                    atomic_grid_weights=grid_atomic_weights,
                    atomic_grid_sizes=atomic_grid_sizes,
                    positions=nuclear_positions,
                    point_counts=point_counts,
                    geometry_residual_energy=residual_energy,
                    local_grid=local_grids,
                )
                energy = self.xc_energies_from_prepared_batch(
                    p_alpha, p_beta, prepared
                ).sum()
                if os.environ.get(
                    "NAO_TILED_COMBINED_ADDITIONAL", "0"
                ) == "1":
                    return (
                        energy,
                        tuple(plan.values for plan in local_grids),
                        tuple(plan.gradients for plan in local_grids),
                    )
                return energy, ao, ao_gradient

            ao, ao_gradient = self._eval_ao_batch(
                nuclear_positions, grid_coordinates
            )
            prepared = PreparedGridBatch(
                ao=ao,
                ao_gradient=ao_gradient,
                coordinates=grid_coordinates,
                grid_weights=grid_weights,
                atomic_grid_weights=grid_atomic_weights,
                atomic_grid_sizes=atomic_grid_sizes,
                positions=nuclear_positions,
                point_counts=point_counts,
                geometry_residual_energy=residual_energy,
            )
            return (
                self.xc_energies_from_prepared_batch(
                    p_alpha, p_beta, prepared
                ).sum(),
                ao,
                ao_gradient,
            )

        # Generic forward AD through the complete XC/AO physics bundle is
        # not yet mixed-adjoint qualified.  Reverse mode is inexpensive at
        # this boundary and agrees with the monolithic force authority.
        force_physics_mode = os.environ.get(
            "NAO_FORCE_PHYSICS_MODE", "reverse"
        )
        precomputed_force_bars = None
        if force_physics_mode == "forward":
            compile_force_bars = (
                os.environ.get("NAO_COMPILE_FORCE_PHYSICS_BARS", "0") == "1"
            )
            if compile_force_bars:
                if (
                    additional_geometry_loss is not None
                    and os.environ.get(
                        "NAO_SPLIT_ADDITIONAL_PHYSICS_VJP", "0"
                    )
                    != "1"
                ):
                    raise RuntimeError(
                        "compiled force bars require a split additional VJP"
                    )
                recompile_limit = int(
                    os.environ.get("NAO_FORCE_JVP_RECOMPILE_LIMIT", "64")
                )
                activation_budget = float(
                    os.environ.get("NAO_FORCE_BARS_MEMORY_BUDGET", "1.0")
                )
                if not 0.0 <= activation_budget <= 1.0:
                    raise ValueError(
                        "NAO_FORCE_BARS_MEMORY_BUDGET must lie in [0, 1]"
                    )
                # AOTAutograd's min-cut partitioner can trade exact forward
                # rematerialization for saved-tensor memory.  WC30 is limited
                # by the joint JVP/VJP activation live range, not parameters;
                # expose that tradeoff without changing the FP32 objective.
                torch._functorch.config.activation_memory_budget = (  # type: ignore[attr-defined]
                    activation_budget
                )
                torch._dynamo.config.recompile_limit = max(  # type: ignore[attr-defined]
                    torch._dynamo.config.recompile_limit, recompile_limit  # type: ignore[attr-defined]
                )
                split = len(physics_outputs)

                def force_scalar_with_aux(*variables):
                    local_values, local_directionals = torch.func.jvp(
                        physics_bundle,
                        (positions, *variables[:split]),
                        (direction, *variables[split:]),
                    )
                    return local_directionals[0], local_values[1:]

                force_gradient = torch.func.grad(
                    force_scalar_with_aux,
                    argnums=tuple(range(2 * split)),
                    has_aux=True,
                )
                force_gradient = torch.compile(
                    force_gradient,
                    fullgraph=False,
                    dynamic=False,
                    mode=os.environ.get(
                        "NAO_FORCE_BARS_COMPILE_MODE", "reduce-overhead"
                    ),
                )
                precomputed_force_bars, endpoint_fields = force_gradient(
                    *physics_outputs,
                    *physics_tangents,
                )
                endpoint_ao, endpoint_ao_gradient = endpoint_fields
                directional_energy = positions.new_zeros(())
            elif os.environ.get("NAO_COMPILE_FORCE_PHYSICS_JVP", "0") == "1":
                recompile_limit = int(
                    os.environ.get("NAO_FORCE_JVP_RECOMPILE_LIMIT", "64")
                )
                torch._dynamo.config.recompile_limit = max(  # type: ignore[attr-defined]
                    torch._dynamo.config.recompile_limit, recompile_limit  # type: ignore[attr-defined]
                )
                primal_count = 1 + len(physics_outputs)

                def complete_jvp(*values):
                    return torch.func.jvp(
                        physics_bundle,
                        values[:primal_count],
                        values[primal_count:],
                    )

                complete_jvp = torch.compile(
                    complete_jvp,
                    fullgraph=(
                        os.environ.get("NAO_FORCE_JVP_FULLGRAPH", "0") == "1"
                    ),
                    dynamic=False,
                    mode=os.environ.get(
                        "NAO_FORCE_JVP_COMPILE_MODE", "reduce-overhead"
                    ),
                )
                physics_values, physics_directionals = complete_jvp(
                    positions,
                    *physics_outputs,
                    direction,
                    *physics_tangents,
                )
            else:
                physics_values, physics_directionals = torch.func.jvp(
                    physics_bundle,
                    (positions, *physics_outputs),
                    (direction, *physics_tangents),
                )
            if precomputed_force_bars is None:
                directional_energy = physics_directionals[0]
                endpoint_ao, endpoint_ao_gradient = physics_values[1:]
                del physics_directionals
        elif force_physics_mode == "reverse":
            physics_positions = positions.detach().requires_grad_(True)
            physics_values = physics_bundle(
                physics_positions, *physics_outputs
            )
            physics_energy_value = physics_values[0]
            endpoint_ao, endpoint_ao_gradient = physics_values[1:]
            energy_bars = torch.autograd.grad(
                physics_energy_value,
                (physics_positions, *physics_outputs),
                create_graph=True,
                allow_unused=True,
            )
            directional_energy = sum(
                torch.sum(bar * tangent)
                for bar, tangent in zip(
                    energy_bars,
                    (direction, *physics_tangents),
                    strict=True,
                )
                if bar is not None
            )
        else:
            raise ValueError(
                f"unknown NAO_FORCE_PHYSICS_MODE={force_physics_mode!r}"
            )
        if profile_events is not None:
            profile_events[3].record()
            assert fine_profile_events is not None
            fine_profile_events[0].record()
        split = len(physics_outputs)
        split_additional_vjp = (
            additional_geometry_loss is not None
            and os.environ.get("NAO_SPLIT_ADDITIONAL_PHYSICS_VJP", "0") == "1"
        )
        combined_endpoint_loss = directional_energy
        if additional_geometry_loss is not None and not split_additional_vjp:
            if raw_controller_boundary and not split_becke_measure:
                (
                    additional_coordinates,
                    additional_weights,
                    additional_atomic_weights,
                    additional_residual,
                ) = finalize_raw_geometry(positions, physics_outputs)
            else:
                (
                    additional_coordinates,
                    additional_weights,
                    additional_atomic_weights,
                    additional_residual,
                ) = physics_outputs
            combined_local_grid = None
            combined_ao = endpoint_ao
            combined_ao_gradient = endpoint_ao_gradient
            if (
                tiled_force_static is not None
                and isinstance(endpoint_ao, (tuple, list))
            ):
                from model.nao.grid_batches import (
                    padded_local_grid_from_payload,
                )

                combined_local_grid = tuple(
                    padded_local_grid_from_payload(
                        static_row[2], values, gradients
                    )
                    for static_row, values, gradients in zip(
                        tiled_force_static,
                        endpoint_ao,
                        endpoint_ao_gradient,
                        strict=True,
                    )
                )
                combined_ao = additional_coordinates.new_empty(
                    (len(combined_local_grid), 0, 0)
                )
                combined_ao_gradient = additional_coordinates.new_empty(
                    (len(combined_local_grid), 3, 0, 0)
                )
            additional_prepared = PreparedGridBatch(
                ao=combined_ao,
                ao_gradient=combined_ao_gradient,
                coordinates=additional_coordinates,
                grid_weights=additional_weights,
                atomic_grid_weights=additional_atomic_weights,
                atomic_grid_sizes=atomic_grid_sizes,
                positions=positions,
                point_counts=point_counts,
                geometry_residual_energy=additional_residual,
                local_grid=combined_local_grid,
            )
            additional_loss = additional_geometry_loss(
                additional_prepared
            )
            combined_endpoint_loss = combined_endpoint_loss + additional_loss
        physics_bars = (
            precomputed_force_bars
            if precomputed_force_bars is not None
            else torch.autograd.grad(
                combined_endpoint_loss,
                (*physics_outputs, *physics_tangents),
                allow_unused=True,
            )
        )
        physics_bars = tuple(
            torch.zeros_like(value) if bar is None else bar
            for value, bar in zip(
                (*physics_outputs, *physics_tangents),
                physics_bars,
                strict=True,
            )
        )
        if fine_profile_events is not None:
            fine_profile_events[1].record()
        if split_additional_vjp:
            # WC30 cannot retain the force mixed-derivative tape and the
            # projected-Fock adjoint simultaneously.  Consume the force tape,
            # then rematerialize only endpoint AO fields for the independent
            # Fock geometry VJP.  Summing the resulting detached cotangents is
            # algebraically identical to differentiating the summed scalar.
            if (
                release_cuda_cache
                and positions.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.cuda.empty_cache()
            if raw_controller_boundary and not split_becke_measure:
                (
                    additional_coordinates,
                    additional_weights,
                    additional_atomic_weights,
                    additional_residual,
                ) = finalize_raw_geometry(positions, physics_outputs)
            else:
                (
                    additional_coordinates,
                    additional_weights,
                    additional_atomic_weights,
                    additional_residual,
                ) = physics_outputs
            additional_local_grid = None
            use_local_additional = (
                tiled_force_static is not None
                and os.environ.get("NAO_TILED_ADDITIONAL_FOCK", "1") == "1"
            )
            if use_local_additional:
                from model.nao.compact import eval_compact_nao
                from model.nao.grid_batches import (
                    materialize_padded_local_grid_batches,
                )

                collocation_policy = os.environ.get(
                    "NAO_COMPACT_COLLOCATION_DTYPE", "fp64"
                ).lower()
                additional_local_rows = []
                for frame_positions, frame_coordinates, static_row in zip(
                    positions,
                    additional_coordinates,
                    tiled_force_static,
                    strict=True,
                ):
                    if collocation_policy == "fp32":
                        frame_positions = frame_positions.float()
                        frame_coordinates = frame_coordinates.float()
                    representation, shell_plan, topology = static_row
                    additional_blocks = eval_compact_nao(
                        representation,
                        frame_positions,
                        frame_coordinates,
                        shell_plan,
                    )
                    additional_local_rows.append(
                        materialize_padded_local_grid_batches(
                            additional_blocks, topology
                        )
                    )
                additional_local_grid = tuple(additional_local_rows)
                if os.environ.get("NAO_PROFILE_LOCALITY", "0") == "1":
                    locality_plans = tuple(
                        plan
                        for frame_grid in additional_local_grid
                        for plan in (
                            frame_grid.density_buckets or (frame_grid,)
                        )
                    )
                    active_entries = sum(
                        int(
                            (
                                plan.point_mask.sum(1)
                                * plan.ao_mask.sum(1)
                            ).sum().item()
                        )
                        for plan in locality_plans
                    )
                    dense_entries = sum(
                        frame_grid.point_count * frame_grid.nao
                        for frame_grid in additional_local_grid
                    )
                    total_points = sum(
                        frame_grid.point_count
                        for frame_grid in additional_local_grid
                    )
                    self.last_local_grid_profile = {
                        "points": total_points,
                        "aos": additional_local_grid[0].nao,
                        "frames": len(additional_local_grid),
                        "tiles": sum(
                            int(plan.points.shape[0]) for plan in locality_plans
                        ),
                        "maximum_active_aos": max(
                            int(plan.ao_mask.sum(1).max().item())
                            for plan in locality_plans
                        ),
                        "mean_active_aos": active_entries
                        / total_points,
                        "active_point_ao_fraction": active_entries
                        / dense_entries,
                    }
                # The local plan is the AO representation.  Empty sentinels
                # prevent an accidental global point-by-AO allocation while
                # preserving the longstanding prepared-batch interface.
                additional_ao = additional_coordinates.new_empty(
                    (len(additional_local_grid), 0, 0)
                )
                additional_ao_gradient = additional_coordinates.new_empty(
                    (len(additional_local_grid), 3, 0, 0)
                )
            else:
                additional_ao, additional_ao_gradient = self._eval_ao_batch(
                    positions, additional_coordinates
                )
            additional_prepared = PreparedGridBatch(
                ao=additional_ao,
                ao_gradient=additional_ao_gradient,
                coordinates=additional_coordinates,
                grid_weights=additional_weights,
                atomic_grid_weights=additional_atomic_weights,
                atomic_grid_sizes=atomic_grid_sizes,
                positions=positions,
                point_counts=point_counts,
                geometry_residual_energy=additional_residual,
                local_grid=additional_local_grid,
            )
            additional_loss = additional_geometry_loss(additional_prepared)
            additional_bars = torch.autograd.grad(
                additional_loss,
                physics_outputs,
                allow_unused=True,
            )
            primal_bars = tuple(
                force_bar
                + (torch.zeros_like(value) if extra_bar is None else extra_bar)
                for value, force_bar, extra_bar in zip(
                    physics_outputs,
                    physics_bars[:split],
                    additional_bars,
                    strict=True,
                )
            )
            physics_bars = primal_bars + physics_bars[split:]
            del additional_ao, additional_ao_gradient, additional_bars
        if fine_profile_events is not None:
            fine_profile_events[2].record()
        if additional_geometry_loss is not None:
            del (
                additional_prepared,
                additional_loss,
            )
        if split_becke_measure:
            final_split = len(physics_outputs)
            final_primal_bars = physics_bars[:final_split]
            final_tangent_bars = physics_bars[final_split:]
            raw_primal_bars = [
                torch.zeros_like(value) for value in controller_outputs
            ]
            raw_tangent_bars = [
                torch.zeros_like(value) for value in controller_tangents
            ]
            total_points = int(controller_outputs[0].shape[1])
            for start in range(0, total_points, becke_point_block):
                stop = min(total_points, start + becke_point_block)
                local_primals = tuple(
                    value[:, start:stop].detach().requires_grad_(True)
                    for value in controller_outputs[:6]
                )
                local_tangents = tuple(
                    value[:, start:stop].detach().requires_grad_(True)
                    for value in controller_tangents[:6]
                )
                local_raw = (*local_primals, controller_outputs[6].detach())
                local_raw_tangent = (
                    *local_tangents,
                    controller_tangents[6].detach(),
                )

                def local_measure(*values):
                    return finalize_raw_geometry_slice(
                        values[0], tuple(values[1:]), start, stop
                    )

                local_primal_cotangents = tuple(
                    bar[:, start:stop].detach()
                    for bar in final_primal_bars[:3]
                )
                local_tangent_cotangents = tuple(
                    bar[:, start:stop].detach()
                    for bar in final_tangent_bars[:3]
                )
                use_compiled_becke_transpose = (
                    compiled_becke_transpose
                    and explicit_becke_jvp
                    and positions.is_cuda
                    and not raw_geometry_metadata.get(
                        "has_symmetry_multiplier", False
                    )
                )
                if use_compiled_becke_transpose:
                    # The analytic product-rule transpose below needs no
                    # second differentiable point-block forward tape.
                    local_outputs = ()
                    local_output_tangents = ()
                elif explicit_becke_jvp:
                    local_outputs, local_output_tangents = (
                        finalize_raw_geometry_slice_directional(
                            positions,
                            local_raw,
                            direction,
                            local_raw_tangent,
                            start,
                            stop,
                        )
                    )
                else:
                    local_outputs, local_output_tangents = torch.func.jvp(
                        local_measure,
                        (positions, *local_raw),
                        (direction, *local_raw_tangent),
                    )
                if use_compiled_becke_transpose:
                    from model.grids.becke import (
                        _becke_local_chunk_directional,
                        becke_partition_first_jet_input_bars,
                        becke_radius_candidate_buckets,
                    )

                    local_bars = [
                        torch.zeros_like(value)
                        for value in (*local_primals, *local_tangents)
                    ]
                    raw_reference_weights = self.template.raw_weights[
                        start:stop
                    ]
                    cutoff_bohr = float(
                        os.environ["NAO_LOCAL_BECKE_CUTOFF_ANGSTROM"]
                    ) / 0.529177210903
                    for batch_index in range(positions.shape[0]):
                        x, controller_weight, radial_value, angular_value, measure, _ = (
                            value[batch_index].detach() for value in local_primals
                        )
                        xd, controller_weight_dot, radial_dot_value, angular_dot_value, measure_dot, _ = (
                            value[batch_index].detach() for value in local_tangents
                        )
                        coordinate_bar, weight_bar, atomic_bar = (
                            value[batch_index] for value in local_primal_cotangents
                        )
                        coordinate_dot_bar, weight_dot_bar, atomic_dot_bar = (
                            value[batch_index] for value in local_tangent_cotangents
                        )
                        candidate_plan = becke_radius_candidate_buckets(
                            x,
                            positions[batch_index],
                            self.template.parent_atoms[start:stop],
                            cutoff_bohr=cutoff_bohr,
                            maximum_work_entries=becke_maximum_work,
                        )
                        partition = x.new_zeros(len(x))
                        partition_dot = x.new_zeros(len(x))
                        plan_chunks = []
                        for rows, candidates, valid, chunk_points in candidate_plan:
                            for chunk_start in range(0, len(rows), chunk_points):
                                chunk_stop = min(
                                    len(rows), chunk_start + chunk_points
                                )
                                chunk_rows = rows[chunk_start:chunk_stop]
                                chunk_candidates = candidates[
                                    chunk_start:chunk_stop
                                ]
                                chunk_valid = valid[chunk_start:chunk_stop]
                                value, value_dot = _becke_local_chunk_directional(
                                    x.index_select(0, chunk_rows),
                                    positions[batch_index],
                                    xd.index_select(0, chunk_rows),
                                    direction[batch_index],
                                    self.template.a_matrix,
                                    chunk_candidates,
                                    chunk_valid,
                                )
                                partition.index_copy_(0, chunk_rows, value)
                                partition_dot.index_copy_(0, chunk_rows, value_dot)
                                plan_chunks.append(
                                    (chunk_rows, chunk_candidates, chunk_valid)
                                )
                        if self.measure_mode == "sampling":
                            pushed = raw_reference_weights
                            pushed_dot = torch.zeros_like(pushed)
                        elif raw_geometry_metadata.get(
                            "has_native_atomic_weights", False
                        ):
                            pushed = controller_weight * angular_value
                            pushed_dot = (
                                controller_weight_dot * angular_value
                                + controller_weight * angular_dot_value
                            )
                        else:
                            pushed = (
                                raw_reference_weights
                                * radial_value
                                * angular_value
                            )
                            pushed_dot = raw_reference_weights * (
                                radial_dot_value * angular_value
                                + radial_value * angular_dot_value
                            )
                        partition_bar = (
                            weight_bar * pushed * measure
                            + weight_dot_bar
                            * (pushed_dot * measure + pushed * measure_dot)
                        )
                        partition_dot_bar = weight_dot_bar * pushed * measure
                        pushed_bar = (
                            weight_bar * partition * measure
                            + weight_dot_bar
                            * (partition_dot * measure + partition * measure_dot)
                        )
                        pushed_dot_bar = weight_dot_bar * partition * measure
                        if self.atomic_measure_mode != "reference":
                            pushed_bar = pushed_bar + atomic_bar
                            pushed_dot_bar = pushed_dot_bar + atomic_dot_bar
                        partition_coordinate_bar = torch.zeros_like(x)
                        partition_direction_bar = torch.zeros_like(xd)
                        for chunk_rows, chunk_candidates, chunk_valid in plan_chunks:
                            x_bar, xd_bar = becke_partition_first_jet_input_bars(
                                x.index_select(0, chunk_rows),
                                positions[batch_index],
                                xd.index_select(0, chunk_rows),
                                direction[batch_index],
                                self.template.a_matrix,
                                chunk_candidates,
                                chunk_valid,
                                partition_bar.index_select(0, chunk_rows),
                                partition_dot_bar.index_select(0, chunk_rows),
                            )
                            partition_coordinate_bar.index_copy_(
                                0, chunk_rows, x_bar
                            )
                            partition_direction_bar.index_copy_(
                                0, chunk_rows, xd_bar
                            )
                        local_bars[0][batch_index].copy_(
                            coordinate_bar + partition_coordinate_bar
                        )
                        local_bars[6][batch_index].copy_(
                            coordinate_dot_bar + partition_direction_bar
                        )
                        local_bars[4][batch_index].copy_(
                            weight_bar * pushed * partition
                            + weight_dot_bar
                            * (pushed_dot * partition + pushed * partition_dot)
                        )
                        local_bars[10][batch_index].copy_(
                            weight_dot_bar * pushed * partition
                        )
                        if self.measure_mode != "sampling":
                            if raw_geometry_metadata.get(
                                "has_native_atomic_weights", False
                            ):
                                local_bars[1][batch_index].copy_(
                                    pushed_bar * angular_value
                                    + pushed_dot_bar * angular_dot_value
                                )
                                local_bars[7][batch_index].copy_(
                                    pushed_dot_bar * angular_value
                                )
                                local_bars[3][batch_index].copy_(
                                    pushed_bar * controller_weight
                                    + pushed_dot_bar * controller_weight_dot
                                )
                                local_bars[9][batch_index].copy_(
                                    pushed_dot_bar * controller_weight
                                )
                            else:
                                scale = raw_reference_weights
                                local_bars[2][batch_index].copy_(
                                    scale
                                    * (
                                        pushed_bar * angular_value
                                        + pushed_dot_bar * angular_dot_value
                                    )
                                )
                                local_bars[8][batch_index].copy_(
                                    scale * pushed_dot_bar * angular_value
                                )
                                local_bars[3][batch_index].copy_(
                                    scale
                                    * (
                                        pushed_bar * radial_value
                                        + pushed_dot_bar * radial_dot_value
                                    )
                                )
                                local_bars[9][batch_index].copy_(
                                    scale * pushed_dot_bar * radial_value
                                )
                    local_scalar = None
                else:
                    local_scalar = sum(
                        torch.sum(value * bar)
                        for value, bar in zip(
                            local_outputs,
                            local_primal_cotangents,
                            strict=True,
                        )
                    ) + sum(
                        torch.sum(value * bar)
                        for value, bar in zip(
                            local_output_tangents,
                            local_tangent_cotangents,
                            strict=True,
                        )
                    )
                    local_bars = torch.autograd.grad(
                        local_scalar,
                        (*local_primals, *local_tangents),
                        allow_unused=True,
                    )
                for index, bar in enumerate(local_bars[:6]):
                    destination = raw_primal_bars[index][:, start:stop]
                    if bar is None:
                        destination.zero_()
                    else:
                        destination.copy_(bar.detach())
                for index, bar in enumerate(local_bars[6:]):
                    destination = raw_tangent_bars[index][:, start:stop]
                    if bar is None:
                        destination.zero_()
                    else:
                        destination.copy_(bar.detach())
                del local_outputs, local_output_tangents, local_scalar, local_bars
            # Geometry residual energy is an identity branch around Becke.
            raw_primal_bars[6] = final_primal_bars[3].detach()
            raw_tangent_bars[6] = final_tangent_bars[3].detach()
            physics_bars = tuple(raw_primal_bars + raw_tangent_bars)
            split = len(controller_outputs)
            # Slices and the final block's detached leaf tensors otherwise
            # remain live in Python locals through controller rematerialization.
            del (
                final_primal_bars,
                final_tangent_bars,
                local_primals,
                local_tangents,
                local_raw,
                local_raw_tangent,
                local_primal_cotangents,
                local_tangent_cotangents,
            )
            if os.environ.get("NAO_AUDIT_EXACT_SPLIT_BOUNDARY", "0") == "1":
                self.last_exact_split_boundary_bars = {
                    "primal": tuple(
                        bar.detach().clone() for bar in physics_bars[:split]
                    ),
                    "tangent": tuple(
                        bar.detach().clone() for bar in physics_bars[split:]
                    ),
                }
            if (
                release_cuda_cache
                and positions.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.cuda.empty_cache()
        if os.environ.get("NAO_AUDIT_EXACT_SPLIT_BOUNDARY", "0") == "1":
            self.last_exact_split_boundary_bars = {
                "primal": tuple(
                    bar.detach().clone() for bar in physics_bars[:split]
                ),
                "tangent": tuple(
                    bar.detach().clone() for bar in physics_bars[split:]
                ),
            }
        boundary_component = os.environ.get(
            "NAO_EXACT_SPLIT_BOUNDARY_COMPONENT", "all"
        ).lower()
        if boundary_component not in {"all", "primal", "mixed"}:
            raise ValueError(
                "NAO_EXACT_SPLIT_BOUNDARY_COMPONENT must be all, primal, or mixed"
            )
        if boundary_component == "primal":
            physics_bars = physics_bars[:split] + tuple(
                torch.zeros_like(bar) for bar in physics_bars[split:]
            )
        elif boundary_component == "mixed":
            physics_bars = tuple(
                torch.zeros_like(bar) for bar in physics_bars[:split]
            ) + physics_bars[split:]
        mixed_gradient_scale = float(
            os.environ.get("NAO_EXACT_SPLIT_MIXED_GRADIENT_SCALE", "1")
        )
        if not math.isfinite(mixed_gradient_scale) or mixed_gradient_scale < 0.0:
            raise ValueError(
                "NAO_EXACT_SPLIT_MIXED_GRADIENT_SCALE must be finite and nonnegative"
            )
        if mixed_gradient_scale != 1.0:
            physics_bars = physics_bars[:split] + tuple(
                mixed_gradient_scale * bar for bar in physics_bars[split:]
            )
        if os.environ.get("NAO_AUDIT_BOUNDARY_FINITE", "0") == "1":
            labels = (
                "coordinates",
                "atomic_weights",
                "radial_jacobian",
                "angular_jacobian",
                "measure_multiplier",
                "raw_measure_multiplier",
                "residual_energy",
            )
            rows = []
            for kind, values in (
                ("primal", physics_bars[:split]),
                ("tangent", physics_bars[split:]),
            ):
                for label, value in zip(labels, values, strict=True):
                    flattened = value.detach().reshape(value.shape[0], -1)
                    for batch_index in range(value.shape[0]):
                        local = flattened[batch_index]
                        finite = torch.isfinite(local)
                        rows.append(
                            {
                                "kind": kind,
                                "label": label,
                                "frame": batch_index,
                                "finite": bool(finite.all().item()),
                                "nonfinite": int((~finite).sum().item()),
                                "maximum_abs": float(
                                    local[finite].abs().max().item()
                                    if finite.any()
                                    else float("nan")
                                ),
                                "norm": float(
                                    torch.linalg.vector_norm(local[finite]).item()
                                    if finite.any()
                                    else float("nan")
                                ),
                            }
                        )
            print({"exact_split_boundary_finite": rows}, flush=True)
        if fine_profile_events is not None:
            fine_profile_events[3].record()
        if profile_events is not None:
            profile_events[4].record()

        # ``physics_bars`` is the complete detached interface adjoint.  Once it
        # exists, none of the force/Fock endpoint fields or the first controller
        # outputs are needed by a rematerialized controller backward.  Keeping
        # these aliases alive made their (potentially very large) point-by-AO
        # storage overlap the second Equiformer tape.  Releasing references here
        # changes neither arithmetic nor recomputation; it only shortens live
        # ranges at the custom-adjoint boundary.
        if rematerialize_controller:
            del (
                endpoint_ao,
                endpoint_ao_gradient,
                physics_outputs,
                physics_tangents,
                geometry_for_physics,
                tangents_for_physics,
                controller_outputs,
                controller_tangents,
                geometry_outputs,
                geometry_tangents,
                directional_energy,
                combined_endpoint_loss,
            )
            if "physics_values" in locals():
                del physics_values
            if "physics_energy_value" in locals():
                del physics_energy_value
            if "energy_bars" in locals():
                del energy_bars
            if "additional_coordinates" in locals():
                del (
                    additional_coordinates,
                    additional_weights,
                    additional_atomic_weights,
                    additional_residual,
                )
            if "combined_ao" in locals():
                del combined_ao, combined_ao_gradient
            if "combined_local_grid" in locals():
                del combined_local_grid
            if "additional_local_grid" in locals():
                del additional_local_grid
            if "additional_local_rows" in locals():
                del additional_local_rows
            if "additional_blocks" in locals():
                del additional_blocks
        defer_controller_backward = os.environ.get(
            "NAO_EXACT_SPLIT_DEFER_CONTROLLER_BACKWARD", "0"
        ) == "1"
        if defer_controller_backward and not rematerialize_controller:
            raise ValueError(
                "deferred controller backward requires controller rematerialization"
            )
        if defer_controller_backward:
            # The ordinary rematerialized scalar leaves one complete controller
            # tape for autograd.backward().  On WC30, gradients accumulated for
            # early Equiformer layers remain live when a later linear layer
            # requests its large batched outer-product workspace.  Compute the
            # exact VJP in bounded parameter groups instead: each group gets a
            # fresh controller/JVP tape, is differentiated exactly, and that
            # tape is released before the next group.  This trades additional
            # controller evaluations for a substantially lower peak without
            # changing the force cotangent or using finite differences.
            parameters = tuple(
                parameter
                for parameter in self.controller.parameters()
                if parameter.requires_grad
            )
            maximum_group_elements = int(
                os.environ.get(
                    "NAO_EXACT_SPLIT_PARAMETER_GROUP_ELEMENTS", "4000000"
                )
            )
            if maximum_group_elements < 1:
                raise ValueError("controller parameter group size must be positive")
            groups: list[tuple[int, ...]] = []
            pending: list[int] = []
            pending_elements = 0
            for index, parameter in enumerate(parameters):
                elements = parameter.numel()
                if pending and pending_elements + elements > maximum_group_elements:
                    groups.append(tuple(pending))
                    pending = []
                    pending_elements = 0
                pending.append(index)
                pending_elements += elements
                # A single tensor larger than the requested bound necessarily
                # forms its own group.
                if pending_elements >= maximum_group_elements:
                    groups.append(tuple(pending))
                    pending = []
                    pending_elements = 0
            if pending:
                groups.append(tuple(pending))

            detached_bars = tuple(bar.detach() for bar in physics_bars)
            primal_bars = detached_bars[:split]
            tangent_bars = detached_bars[split:]
            class _BoundedControllerVJP(torch.autograd.Function):
                @staticmethod
                def forward(ctx, *unused_parameters):
                    # Parameters are explicit inputs so the returned scalar has
                    # the normal optimizer/autograd contract.  The numerical
                    # value is irrelevant; its backward supplies the exact VJP.
                    return positions.new_zeros(())

                @staticmethod
                def backward(ctx, output_bar):
                    accumulated: list[torch.Tensor | None] = [None] * len(parameters)
                    with torch.enable_grad():
                        for group in groups:
                            local_positions = positions.detach().requires_grad_(True)
                            rematerialization_mode = (
                                exact_split_controller_rematerialization_mode()
                            )
                            with saved_controller_tensors():
                                if rematerialization_mode == "forward":
                                    local_outputs, local_tangents = torch.func.jvp(
                                        geometry_function,
                                        (local_positions,),
                                        (direction,),
                                    )
                                elif rematerialization_mode == "reverse":
                                    local_outputs = geometry_function(
                                        local_positions
                                    )
                                    local_probes = tuple(
                                        torch.zeros_like(value, requires_grad=True)
                                        for value in local_outputs
                                    )
                                    local_probe_scalar = sum(
                                        torch.sum(value * probe)
                                        for value, probe in zip(
                                            local_outputs,
                                            local_probes,
                                            strict=True,
                                        )
                                    )
                                    (local_position_vjp,) = torch.autograd.grad(
                                        local_probe_scalar,
                                        local_positions,
                                        create_graph=True,
                                    )
                                    local_tangents = torch.autograd.grad(
                                        torch.sum(local_position_vjp * direction),
                                        local_probes,
                                        create_graph=True,
                                        allow_unused=True,
                                    )
                                    local_tangents = tuple(
                                        torch.zeros_like(value)
                                        if tangent is None
                                        else tangent
                                        for value, tangent in zip(
                                            local_outputs,
                                            local_tangents,
                                            strict=True,
                                        )
                                    )
                                else:
                                    raise ValueError(
                                        "unknown controller rematerialization mode "
                                        f"{rematerialization_mode!r}"
                                    )
                            local_scalar = sum(
                                torch.sum(value * bar)
                                for value, bar in zip(
                                    local_outputs, primal_bars, strict=True
                                )
                            ) + sum(
                                torch.sum(value * bar)
                                for value, bar in zip(
                                    local_tangents, tangent_bars, strict=True
                                )
                            )
                            selected = tuple(parameters[index] for index in group)
                            local_gradients = torch.autograd.grad(
                                local_scalar,
                                selected,
                                allow_unused=True,
                            )
                            for index, gradient in zip(
                                group, local_gradients, strict=True
                            ):
                                if gradient is not None:
                                    accumulated[index] = gradient * output_bar
                            del (
                                local_positions,
                                local_outputs,
                                local_tangents,
                                local_scalar,
                                selected,
                                local_gradients,
                            )
                            if rematerialization_mode == "reverse":
                                del (
                                    local_probes,
                                    local_probe_scalar,
                                    local_position_vjp,
                                )
                            if (
                                positions.is_cuda
                                and not torch.cuda.is_current_stream_capturing()
                            ):
                                torch.cuda.empty_cache()
                    return tuple(accumulated)

            result = _BoundedControllerVJP.apply(*parameters)
            if profile_events is not None:
                profile_events[5].record()
                profile_events[5].synchronize()
                names = (
                    "geometry_forward",
                    "geometry_directional",
                    "force_physics",
                    "additional_physics",
                    "scalar_assembly",
                )
                self.last_exact_split_profile_ms = {
                    name: float(left.elapsed_time(right))
                    for name, left, right in zip(
                        names,
                        profile_events[:-1],
                        profile_events[1:],
                        strict=True,
                    )
                }
                assert fine_profile_events is not None
                self.last_exact_split_profile_ms.update(
                    {
                        "force_mixed_vjp": float(
                            fine_profile_events[0].elapsed_time(
                                fine_profile_events[1]
                            )
                        ),
                        "projected_fock_vjp": float(
                            fine_profile_events[1].elapsed_time(
                                fine_profile_events[2]
                            )
                        ),
                        "becke_cotangent_transpose": float(
                            fine_profile_events[2].elapsed_time(
                                fine_profile_events[3]
                            )
                        ),
                    }
                )
            return result
        if rematerialize_controller:
            # The qualified forward controller JVP retains a substantially
            # smaller parameter-gradient tape than reverse-over-reverse for
            # WC30.  Reverse remains an authority/debug path.
            rematerialized_positions = positions.detach().requires_grad_(True)
            rematerialization_mode = (
                exact_split_controller_rematerialization_mode()
            )
            if rematerialization_mode == "forward":
                geometry_outputs, geometry_tangents = torch.func.jvp(
                    geometry_function,
                    (rematerialized_positions,),
                    (direction,),
                )
            elif rematerialization_mode == "reverse":
                geometry_outputs = geometry_function(rematerialized_positions)
                rematerialized_probes = tuple(
                    torch.zeros_like(value, requires_grad=True)
                    for value in geometry_outputs
                )
                rematerialized_probe_scalar = sum(
                    torch.sum(value * probe)
                    for value, probe in zip(
                        geometry_outputs, rematerialized_probes, strict=True
                    )
                )
                (rematerialized_position_vjp,) = torch.autograd.grad(
                    rematerialized_probe_scalar,
                    rematerialized_positions,
                    create_graph=True,
                )
                geometry_tangents = torch.autograd.grad(
                    torch.sum(rematerialized_position_vjp * direction),
                    rematerialized_probes,
                    create_graph=True,
                    allow_unused=True,
                )
                geometry_tangents = tuple(
                    torch.zeros_like(value) if tangent is None else tangent
                    for value, tangent in zip(
                        geometry_outputs, geometry_tangents, strict=True
                    )
                )
            else:
                raise ValueError(
                    "unknown controller rematerialization mode "
                    f"{rematerialization_mode!r}"
                )
            controller_outputs = geometry_outputs
            controller_tangents = geometry_tangents
        result = sum(
            torch.sum(value * bar.detach())
            for value, bar in zip(
                controller_outputs, physics_bars[:split], strict=True
            )
        ) + sum(
            torch.sum(value * bar.detach())
            for value, bar in zip(
                controller_tangents, physics_bars[split:], strict=True
            )
        )
        if profile_events is not None:
            profile_events[5].record()
            profile_events[5].synchronize()
            names = (
                "geometry_forward",
                "geometry_directional",
                "force_physics",
                "additional_physics",
                "scalar_assembly",
            )
            self.last_exact_split_profile_ms = {
                name: float(left.elapsed_time(right))
                for name, left, right in zip(
                    names,
                    profile_events[:-1],
                    profile_events[1:],
                    strict=True,
                )
            }
            assert fine_profile_events is not None
            self.last_exact_split_profile_ms.update(
                {
                    "force_mixed_vjp": float(
                        fine_profile_events[0].elapsed_time(
                            fine_profile_events[1]
                        )
                    ),
                    "projected_fock_vjp": float(
                        fine_profile_events[1].elapsed_time(
                            fine_profile_events[2]
                        )
                    ),
                    "becke_cotangent_transpose": float(
                        fine_profile_events[2].elapsed_time(
                            fine_profile_events[3]
                        )
                    ),
                }
            )
        return result

    def prepare_density_batch(
        self,
        positions: torch.Tensor,
        *,
        detach_geometry: bool = True,
        evaluate_ao: bool = True,
        controller_p_alpha: torch.Tensor | None = None,
        controller_p_beta: torch.Tensor | None = None,
        precomputed_controller_features: list[torch.Tensor] | None = None,
    ) -> PreparedGridBatch:
        """Build density-independent state once for fixed-geometry SCF.

        ``detach_geometry=True`` is the strict fixed-geometry initializer path: the
        numerical solver uses the current learned grid, but its trajectory
        backward reaches the density initializer only.  Force/grid training
        continues to use :meth:`xc_energies_from_batch`, where geometry stays
        live.
        """

        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions need shape [batch,atoms,3]")

        def build() -> PreparedGridBatch:
            with self._teacher_density_context(
                controller_p_alpha,
                controller_p_beta,
            ):
                if precomputed_controller_features is None:
                    transports, weights, atomic_weights, diagnostics = (
                        self._build_geometry_batch(positions)
                    )
                else:
                    transports, weights, atomic_weights, diagnostics = (
                        self._build_geometry_batch(
                            positions,
                            precomputed_controller_features=(
                                precomputed_controller_features
                            ),
                        )
                    )
            coordinates = torch.stack([transport.coordinates for transport in transports])
            (
                coordinates,
                weights,
                atomic_weights,
                atomic_grid_sizes,
            ) = self._apply_point_plan_before_ao(coordinates, weights, atomic_weights)
            if evaluate_ao:
                ao, ao_gradient = self._eval_ao_batch(positions, coordinates)
            else:
                # Compact-NAO deployment evaluates its own numerical orbitals
                # directly on the learned points.  Building the Gaussian
                # teacher AO fields here duplicated an unused operator stage.
                ao = coordinates.new_empty(
                    coordinates.shape[0], coordinates.shape[1], 0
                )
                ao_gradient = coordinates.new_empty(
                    coordinates.shape[0], coordinates.shape[1], 3, 0
                )
            self.last_transport_grids = tuple(transports)
            self.last_transport_grid = transports[-1]
            self.last_diagnostics = diagnostics
            point_count = int(coordinates.shape[-2])
            return PreparedGridBatch(
                ao=ao,
                ao_gradient=ao_gradient,
                coordinates=coordinates,
                grid_weights=weights,
                atomic_grid_weights=atomic_weights,
                atomic_grid_sizes=atomic_grid_sizes,
                positions=positions,
                point_counts=(point_count,) * int(positions.shape[0]),
                geometry_residual_energy=diagnostics.get(
                    "geometry_residual_energy"
                ),
            )

        if not detach_geometry:
            return build()
        with torch.no_grad():
            prepared = build()
        return PreparedGridBatch(
            ao=prepared.ao.detach(),
            ao_gradient=prepared.ao_gradient.detach(),
            coordinates=prepared.coordinates.detach(),
            grid_weights=prepared.grid_weights.detach(),
            atomic_grid_weights=prepared.atomic_grid_weights.detach(),
            atomic_grid_sizes=prepared.atomic_grid_sizes.detach(),
            positions=prepared.positions.detach(),
            point_counts=prepared.point_counts,
            geometry_residual_energy=(
                None
                if prepared.geometry_residual_energy is None
                else prepared.geometry_residual_energy.detach()
            ),
        )

    def xc_energies_from_prepared_batch(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Evaluate new densities without rebuilding geometry or AO tensors."""

        packed = self.density_features_from_prepared_batch(
            p_alpha,
            p_beta,
            prepared,
        )
        return self.xc_energies_from_prepared_features_batch(
            packed,
            prepared,
        )

    def xc_energies_from_prepared_features_batch(
        self,
        packed: dict[str, torch.Tensor],
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Integrate already-constructed pointwise XC descriptors.

        This boundary lets projected operator objectives add only their
        requested MO-product directions to the physical density features.
        It avoids differentiating with respect to a dense AO density matrix
        solely to recover a small OV or valence-VV block.
        """

        reference_alpha = self._reference_center_p_alpha
        reference_beta = self._reference_center_p_beta
        if reference_alpha is None or reference_beta is None:
            return self._raw_xc_energies_from_prepared_features_batch(
                packed,
                prepared,
            )

        # AO density descriptors (rho, grad rho, tau) are linear in P.  A JVP
        # of the scalar at the explicit neutral reference therefore produces
        # exactly <P-P0, V(P0)> without materializing a dense AO operator.
        batch = len(prepared.point_counts)
        reference_alpha = reference_alpha.to(prepared.positions)
        reference_beta = reference_beta.to(prepared.positions)
        if reference_alpha.ndim == 2:
            reference_alpha = reference_alpha.unsqueeze(0).expand(batch, -1, -1)
        if reference_beta.ndim == 2:
            reference_beta = reference_beta.unsqueeze(0).expand(batch, -1, -1)
        if (
            reference_alpha.ndim != 3
            or reference_beta.shape != reference_alpha.shape
            or reference_alpha.shape[0] != batch
        ):
            raise ValueError(
                "reference density context does not match the prepared batch"
            )
        reference_packed = self.density_features_from_prepared_batch(
            reference_alpha,
            reference_beta,
            prepared,
        )
        electronic_names = ("density", "grad", "kin")
        reference_values = tuple(reference_packed[name] for name in electronic_names)
        directions = tuple(
            packed[name] - reference_packed[name] for name in electronic_names
        )

        def reference_energy(
            density: torch.Tensor,
            gradient: torch.Tensor,
            kinetic: torch.Tensor,
        ) -> torch.Tensor:
            local = dict(reference_packed)
            local["density"] = density
            local["grad"] = gradient
            local["kin"] = kinetic
            return self._raw_xc_energies_from_prepared_features_batch(
                local,
                prepared,
            )

        reference_energy_value, reference_linear_value = torch.func.jvp(
            reference_energy,
            reference_values,
            directions,
        )
        physical_energy = self._raw_xc_energies_from_prepared_features_batch(
            packed,
            prepared,
        )
        return physical_energy - reference_energy_value - reference_linear_value

    def _raw_xc_energies_from_prepared_features_batch(
        self,
        packed: dict[str, torch.Tensor],
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Integrate an uncentered XC feature batch."""

        energy_density = self._exc_density_from_prepared_features_batch(
            packed,
            prepared,
        )
        batch = len(prepared.point_counts)
        if batch == 1:
            # Fixed-topology MD is a single molecule.  Avoid constructing a
            # CUDA counts tensor, repeat-interleave index, zero buffer, and
            # index-add for what is exactly one weighted reduction.
            grid_energy = (
                energy_density.reshape(-1).to(
                    dtype=packed["grid_weights"].dtype
                )
                * packed["grid_weights"].reshape(-1)
            ).sum().reshape(1)
        else:
            grid_energy = weighted_segment_sum(
                energy_density,
                packed["grid_weights"],
                prepared.point_counts,
                dtype=packed["grid_weights"].dtype,
            )
        if prepared.geometry_residual_energy is None:
            return grid_energy
        return grid_energy + prepared.geometry_residual_energy.to(
            grid_energy
        ).reshape(grid_energy.shape)

    def _exc_density_from_prepared_features_batch(
        self,
        packed: dict[str, torch.Tensor],
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Evaluate the frozen functional in exact independent-frame blocks.

        The packed batch representation contains no coupling between
        independent molecules: each frame contributes a consecutive set of
        atomic grids and coarse atoms.  Evaluating those frames in smaller
        groups therefore changes only the peak workspace of the frozen neural
        functional, not the declared physical objective or optimizer batch.

        ``NAO_FRAME_BLOCK`` is intentionally a physics-kernel blocking
        control.  It is not gradient accumulation: all returned densities
        remain in one autograd graph and one coherent optimizer update.
        """

        batch = len(prepared.point_counts)
        frame_block = int(os.environ.get("NAO_FRAME_BLOCK", "0"))
        if frame_block <= 0 or frame_block >= batch:
            return self.functional.get_exc_density(packed)

        if prepared.positions.ndim != 3:
            raise ValueError(
                "blocked prepared XC evaluation requires batched positions"
            )
        atoms_per_frame = int(prepared.positions.shape[1])
        expected_atomic_sizes = batch * atoms_per_frame
        if int(packed["atomic_grid_sizes"].numel()) != expected_atomic_sizes:
            raise ValueError(
                "blocked prepared XC evaluation requires fixed atom count"
            )

        point_offsets = [0]
        for count in prepared.point_counts:
            point_offsets.append(point_offsets[-1] + int(count))

        energy_density_blocks = []
        for frame_start in range(0, batch, frame_block):
            frame_stop = min(batch, frame_start + frame_block)
            point_start = point_offsets[frame_start]
            point_stop = point_offsets[frame_stop]
            atom_start = frame_start * atoms_per_frame
            atom_stop = frame_stop * atoms_per_frame
            block_features = {
                "density": packed["density"][:, point_start:point_stop],
                "grad": packed["grad"][:, :, point_start:point_stop],
                "kin": packed["kin"][:, point_start:point_stop],
                "grid_coords": packed["grid_coords"][point_start:point_stop],
                "grid_weights": packed["grid_weights"][point_start:point_stop],
                "atomic_grid_weights": packed["atomic_grid_weights"][
                    point_start:point_stop
                ],
                "atomic_grid_sizes": packed["atomic_grid_sizes"][
                    atom_start:atom_stop
                ],
                "coarse_0_atomic_coords": packed["coarse_0_atomic_coords"][
                    atom_start:atom_stop
                ],
                "atomic_grid_size_bound_shape": packed[
                    "atomic_grid_size_bound_shape"
                ],
            }
            energy_density_blocks.append(
                self.functional.get_exc_density(block_features)
            )
        return torch.cat(energy_density_blocks, dim=0)

    def density_features_from_prepared_batch(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> dict[str, torch.Tensor]:
        """Build the packed XC feature dictionary for arbitrary densities.

        This is the reusable electronic boundary for density-conditioned
        models that share the accepted sparse grid and AO evaluation with
        the XC functional.  In particular, learned Hartree heads can consume its
        explicitly returned atom states without introducing a second grid or
        detaching the density graph.
        """

        if (
            p_alpha.ndim != 3
            or p_beta.shape != p_alpha.shape
            or p_alpha.shape[0] != len(prepared.point_counts)
        ):
            raise ValueError("prepared density batch shape mismatch")
        # Static fixed-geometry banks may deliberately store AO tensors in float32.
        # The neural descriptors are float32; carrying its pointwise
        # density graph in float32 approximately halves trajectory memory,
        # while the AO density, RI-J, eigensolver, and returned Vxc remain
        # float64 through the differentiable cast.
        neural_dtype = module_floating_dtype(self.functional)
        if prepared.local_grid is None:
            density, gradient, kinetic = _neural_spin_density_features(
                p_alpha,
                p_beta,
                prepared.ao,
                prepared.ao_gradient,
                neural_dtype=neural_dtype,
            )
        else:
            from model.nao.grid_batches import (
                contract_density_descriptor_groups_padded,
            )

            local_grids = (
                prepared.local_grid
                if isinstance(prepared.local_grid, (tuple, list))
                else (prepared.local_grid,)
            )
            if len(local_grids) != p_alpha.shape[0]:
                raise ValueError("local prepared-grid batch length mismatch")
            batch_density = []
            batch_gradient = []
            batch_kinetic = []
            for frame, local_grid in enumerate(local_grids):
                grouped_density = torch.stack(
                    (p_alpha[frame], p_beta[frame])
                ).to(local_grid.values)
                rho, rho_gradient, tau = (
                    contract_density_descriptor_groups_padded(
                        grouped_density, local_grid
                    )
                )
                batch_density.append(rho)
                batch_gradient.append(rho_gradient.permute(0, 2, 1))
                batch_kinetic.append(tau)
            density = torch.stack(batch_density).to(neural_dtype)
            gradient = torch.stack(batch_gradient).to(neural_dtype)
            kinetic = torch.stack(batch_kinetic).to(neural_dtype)
        density = density.clamp_min(self.controller.config.density_derivative_floor)
        batch = int(p_alpha.shape[0])
        bound_shape = getattr(
            self,
            "_atomic_grid_size_bound_shape",
            None,
        )
        if bound_shape is None:
            # Lightweight test doubles and legacy hand-constructed instances
            # may bypass ``__init__``.  Production modules always use the
            # registered, allocation-free sentinel above.
            bound_shape = torch.zeros(
                int(prepared.atomic_grid_sizes.max()),
                0,
                dtype=torch.long,
                device=p_alpha.device,
            )
        return {
            "density": density.permute(1, 0, 2).reshape(2, -1),
            "grad": gradient.permute(1, 2, 0, 3).reshape(2, 3, -1),
            "kin": kinetic.permute(1, 0, 2).reshape(2, -1),
            "grid_coords": prepared.coordinates.reshape(-1, 3),
            "grid_weights": prepared.grid_weights.reshape(-1),
            "atomic_grid_weights": (prepared.atomic_grid_weights.reshape(-1)),
            "atomic_grid_sizes": (
                prepared.atomic_grid_sizes
                if batch == 1
                else prepared.atomic_grid_sizes.repeat(batch)
            ),
            "coarse_0_atomic_coords": prepared.positions.reshape(-1, 3),
            # The molecular topology and parent rule are fixed in this
            # functional.  Reusing the registered size sentinel avoids a
            # device-to-host ``max().item()`` synchronization and allocation
            # on every SCF Fock build.
            "atomic_grid_size_bound_shape": bound_shape,
        }

    def point_energy_partials(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return total XC energy, point contributions, and weight partials."""

        features = self.build_features(p_alpha, p_beta, positions)
        density = self.functional.get_exc_density(features).to(dtype=features["grid_weights"].dtype)
        energy, contributions, weight_partials = point_energy_partials(
            density,
            features["grid_weights"],
        )
        return (
            self._add_geometry_residual(
                energy,
                self.last_diagnostics,
            ),
            contributions,
            weight_partials,
        )

    def point_coordinate_partials(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return XC energy and its partial derivative with respect to nodes."""

        features = self.build_features(p_alpha, p_beta, positions)
        density = self.functional.get_exc_density(features).to(dtype=features["grid_weights"].dtype)
        energy, _, _ = point_energy_partials(density, features["grid_weights"])
        gradient = point_coordinate_partials(
            energy,
            features["grid_coords"],
            create_graph=create_graph,
        )
        return energy, gradient

    def xc_energy_at_positions(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if self._reference_center_p_alpha is not None:
            if p_alpha.ndim != 2 or p_beta.shape != p_alpha.shape:
                raise ValueError(
                    "single-frame centered XC requires [ao,ao] spin densities"
                )
            return self.xc_energies_from_batch(
                p_alpha.unsqueeze(0),
                p_beta.unsqueeze(0),
                positions.unsqueeze(0),
            )[0]
        features = self.build_features(p_alpha, p_beta, positions)
        grid_energy = self.functional.get_exc(features)
        return self._add_geometry_residual(
            grid_energy,
            self.last_diagnostics,
        )

    def xc_energy(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        molecule: Any,
        *,
        overlap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del overlap
        positions = torch.as_tensor(
            np.asarray(molecule.atom_coords(), dtype=np.float64),
            dtype=p_alpha.dtype,
            device=p_alpha.device,
        )
        return self.xc_energy_at_positions(p_alpha, p_beta, positions)

    def materialize_vxc(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
        molecule: Any,
        *,
        overlap: torch.Tensor | None = None,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = p_alpha.detach().clone().requires_grad_(True)
        beta = p_beta.detach().clone().requires_grad_(True)
        energy = self.xc_energy(alpha, beta, molecule, overlap=overlap)
        value_alpha, value_beta = torch.autograd.grad(
            energy,
            (alpha, beta),
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        return (
            0.5 * (value_alpha + value_alpha.mT),
            0.5 * (value_beta + value_beta.mT),
            energy,
        )

    def forward(self, p_alpha, p_beta, molecule, *, overlap=None):
        return self.xc_energy(p_alpha, p_beta, molecule, overlap=overlap)


