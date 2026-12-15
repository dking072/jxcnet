"""Solver-free finite-cell exchange on an atom-centred quadrature.

This module implements the deterministic short/intermediate-range exchange
chart.  A quadrature point represents a
normalised spherical Gaussian cell whose width is inferred from the raw
atomic cell volume.  The Coulomb interaction between two cells is analytic,
so neither an auxiliary metric nor a quadrature-weight solve is required.

The implementation is deliberately atom-pair blocked.  It never materialises
the global point-pair density kernel, and the topology can be compiled with a
fixed geometric skin for trajectory use.  The electronic functional remains
exactly quadratic in the supplied density-matrix deformation, giving an
analytic self-adjoint operator and HVP from the same scalar energy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn

__all__ = [
    "AnalyticGridExchangeEvaluation",
    "AnalyticGridExchangeTopology",
    "FiniteCellAnalyticExchange",
    "compile_analytic_grid_exchange_topology",
    "finite_cell_coulomb",
]


@dataclass(frozen=True)
class AnalyticGridExchangeTopology:
    """Persistent atom-pair plan for the blocked finite-cell functional."""

    atomic_grid_sizes: tuple[int, ...]
    point_slices: tuple[tuple[int, int], ...]
    atom_pairs: tuple[tuple[int, int], ...]
    pair_cutoff_bohr: float | None
    skin_bohr: float

    @property
    def atoms(self) -> int:
        return len(self.atomic_grid_sizes)

    @property
    def points(self) -> int:
        return sum(self.atomic_grid_sizes)

    @property
    def largest_point_pair_block(self) -> int:
        return max(
            self.atomic_grid_sizes[left] * self.atomic_grid_sizes[right]
            for left, right in self.atom_pairs
        )

    def validate(self, atomic_grid_sizes: torch.Tensor, atoms: int) -> None:
        sizes = tuple(int(value) for value in atomic_grid_sizes.detach().cpu())
        if sizes != self.atomic_grid_sizes:
            raise ValueError("finite-cell topology and atomic grid sizes disagree")
        if atoms != self.atoms:
            raise ValueError("finite-cell topology and atom count disagree")


@dataclass(frozen=True)
class AnalyticGridExchangeEvaluation:
    """Energy/operator result and bounded-work telemetry."""

    energy: torch.Tensor
    operator: torch.Tensor
    atom_pairs: int
    point_pair_scalars: int
    largest_point_pair_block: int


def _sizes_tuple(atomic_grid_sizes: torch.Tensor) -> tuple[int, ...]:
    if atomic_grid_sizes.ndim != 1 or atomic_grid_sizes.numel() == 0:
        raise ValueError("atomic grid sizes must be a nonempty vector")
    sizes = tuple(int(value) for value in atomic_grid_sizes.detach().cpu())
    if any(size <= 0 for size in sizes):
        raise ValueError("every atom must own at least one grid point")
    return sizes


def compile_analytic_grid_exchange_topology(
    atomic_grid_sizes: torch.Tensor,
    positions_bohr: torch.Tensor,
    *,
    pair_cutoff_bohr: float | None = None,
    skin_bohr: float = 0.0,
) -> AnalyticGridExchangeTopology:
    """Compile a geometry-detached atom-pair list with optional skin.

    The physical pair window is still evaluated from the live geometry.  The
    skin changes only which zero-capable blocks are present in the execution
    plan, so rebuilding this object cannot change the represented energy.
    """

    sizes = _sizes_tuple(atomic_grid_sizes)
    if positions_bohr.ndim == 3:
        if positions_bohr.shape[0] != 1:
            raise ValueError("topology compilation accepts one geometry")
        positions_bohr = positions_bohr[0]
    if positions_bohr.shape != (len(sizes), 3):
        raise ValueError("positions must have shape [atoms,3]")
    if pair_cutoff_bohr is not None and pair_cutoff_bohr <= 0.0:
        raise ValueError("pair cutoff must be positive")
    if skin_bohr < 0.0:
        raise ValueError("topology skin must be nonnegative")

    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    point_slices = tuple(zip(starts[:-1], starts[1:], strict=True))
    pairs: list[tuple[int, int]] = []
    detached = positions_bohr.detach()
    for left in range(len(sizes)):
        for right in range(left, len(sizes)):
            if pair_cutoff_bohr is not None and left != right:
                distance = torch.linalg.vector_norm(
                    detached[left] - detached[right]
                )
                if float(distance) > float(pair_cutoff_bohr) + float(skin_bohr):
                    continue
            pairs.append((left, right))
    return AnalyticGridExchangeTopology(
        atomic_grid_sizes=sizes,
        point_slices=point_slices,
        atom_pairs=tuple(pairs),
        pair_cutoff_bohr=(
            None if pair_cutoff_bohr is None else float(pair_cutoff_bohr)
        ),
        skin_bohr=float(skin_bohr),
    )


def _c2_rising_switch(
    distance: torch.Tensor,
    start: float,
    stop: float,
) -> torch.Tensor:
    if not 0.0 <= start < stop:
        raise ValueError("switch radii must satisfy 0 <= start < stop")
    coordinate = ((distance - float(start)) / (float(stop) - float(start))).clamp(
        0.0, 1.0
    )
    return coordinate**3 * (
        10.0 + coordinate * (-15.0 + 6.0 * coordinate)
    )


def _c2_falling_switch(
    distance: torch.Tensor,
    onset: float,
    cutoff: float,
) -> torch.Tensor:
    return 1.0 - _c2_rising_switch(distance, onset, cutoff)


def finite_cell_coulomb(
    displacement: torch.Tensor,
    left_sigma: torch.Tensor,
    right_sigma: torch.Tensor,
    *,
    omega_bohr_inverse: float | None = None,
) -> torch.Tensor:
    r"""Return ``erf(kappa R) / R`` for normalised Gaussian cells.

    The coincident limit is evaluated by an even Taylor series.  This avoids
    both a numerical ``0/0`` and an undefined distance derivative on diagonal
    point pairs.
    """

    if displacement.shape[-1] != 3:
        raise ValueError("displacement vectors must have final dimension 3")
    if torch.any(left_sigma <= 0.0) or torch.any(right_sigma <= 0.0):
        raise ValueError("finite-cell widths must be positive")
    squared_distance = displacement.square().sum(dim=-1)
    denominator = 2.0 * (
        left_sigma.square()[..., :, None]
        + right_sigma.square()[..., None, :]
    )
    if omega_bohr_inverse is not None:
        if omega_bohr_inverse <= 0.0:
            raise ValueError("range-separation omega must be positive")
        denominator = denominator + float(omega_bohr_inverse) ** -2
    kappa = denominator.rsqrt()
    x_squared = kappa.square() * squared_distance
    # erf(x)/R = 2*kappa/sqrt(pi) *
    # [1 - x^2/3 + x^4/10 - x^6/42 + O(x^8)].
    series = (2.0 / math.sqrt(math.pi)) * kappa * (
        1.0
        + x_squared
        * (-1.0 / 3.0 + x_squared * (1.0 / 10.0 - x_squared / 42.0))
    )
    tiny = torch.finfo(squared_distance.dtype).tiny
    distance = squared_distance.clamp_min(tiny).sqrt()
    regular = torch.special.erf(kappa * distance) / distance
    return torch.where(x_squared < 1.0e-6, series, regular)


class FiniteCellAnalyticExchange(nn.Module):
    r"""Analytic finite-cell exchange on the complete accepted atom grid.

    Width parameters are shared by element and are the only optional fitted
    quantities.  With one species-independent entry this is the G0 model; an
    entry per element is GZ.  No atom index, molecular size, or global geometry
    enters the parameterisation.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        *,
        initial_width_scale: float = 1.0,
        width_scales_by_atomic_number: Mapping[int, float] | None = None,
        trainable_widths: bool = False,
        radial_shells_by_atomic_number: Mapping[int, int] | None = None,
        angular_points_per_shell: int = 50,
        trainable_radial_widths: bool = False,
        gaussian_components: int = 1,
        component_width_multipliers: tuple[float, ...] | None = None,
        component_weights: tuple[float, ...] | None = None,
        trainable_components: bool = False,
        omega_bohr_inverse: float = 0.2,
        short_range_fraction: float = 0.222036,
        lr_switch_start_bohr: float = 6.0 / 0.529177210903,
        lr_switch_stop_bohr: float = 8.0 / 0.529177210903,
        pair_cutoff_bohr: float | None = None,
        pair_cutoff_onset_fraction: float = 0.8,
        minimum_cell_volume: float = 1.0e-18,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if initial_width_scale <= 0.0:
            raise ValueError("initial cell-width scale must be positive")
        if omega_bohr_inverse <= 0.0:
            raise ValueError("range-separation omega must be positive")
        if not 0.0 <= short_range_fraction <= 1.0:
            raise ValueError("short-range fraction must lie in [0,1]")
        if not 0.0 <= pair_cutoff_onset_fraction < 1.0:
            raise ValueError("cutoff onset fraction must lie in [0,1)")
        if minimum_cell_volume <= 0.0:
            raise ValueError("minimum cell volume must be positive")
        if angular_points_per_shell < 1:
            raise ValueError("angular points per radial shell must be positive")
        if gaussian_components not in (1, 2):
            raise ValueError("finite-cell exchange supports one or two Gaussians")
        scales = torch.full(
            (species.numel(),), float(initial_width_scale), dtype=torch.float64
        )
        for atomic_number, scale in (width_scales_by_atomic_number or {}).items():
            if scale <= 0.0:
                raise ValueError("element cell-width scales must be positive")
            matches = torch.nonzero(species == int(atomic_number)).flatten()
            if matches.numel() != 1:
                raise ValueError(
                    f"width scale supplied for absent atomic number {atomic_number}"
                )
            scales[int(matches.item())] = float(scale)
        self.register_buffer("species_atomic_numbers", species)
        self.log_width_scales = nn.Parameter(
            scales.log(), requires_grad=bool(trainable_widths)
        )
        radial_counts = torch.zeros_like(species)
        for atomic_number, count in (radial_shells_by_atomic_number or {}).items():
            if int(count) < 1:
                raise ValueError("radial shell counts must be positive")
            matches = torch.nonzero(species == int(atomic_number)).flatten()
            if matches.numel() != 1:
                raise ValueError(
                    f"radial shells supplied for absent atomic number {atomic_number}"
                )
            radial_counts[int(matches.item())] = int(count)
        if radial_shells_by_atomic_number and torch.any(radial_counts == 0):
            missing = species[radial_counts == 0].tolist()
            raise ValueError(f"radial shell counts are missing for species {missing}")
        maximum_radial_shells = int(radial_counts.max()) if radial_counts.numel() else 0
        self.register_buffer("radial_shell_counts", radial_counts)
        self.radial_log_width_offsets = nn.Parameter(
            torch.zeros(
                species.numel(), maximum_radial_shells, dtype=torch.float64
            ),
            requires_grad=bool(trainable_radial_widths),
        )
        self.angular_points_per_shell = int(angular_points_per_shell)
        if component_width_multipliers is None:
            component_width_multipliers = (
                (1.0,) if gaussian_components == 1 else (0.5, 2.0)
            )
        if component_weights is None:
            component_weights = tuple(1.0 / gaussian_components for _ in range(gaussian_components))
        if (
            len(component_width_multipliers) != gaussian_components
            or len(component_weights) != gaussian_components
            or any(value <= 0.0 for value in component_width_multipliers)
            or any(value <= 0.0 for value in component_weights)
        ):
            raise ValueError("invalid Gaussian component parameters")
        normalized_weights = torch.as_tensor(component_weights, dtype=torch.float64)
        normalized_weights = normalized_weights / normalized_weights.sum()
        self.component_log_width_multipliers = nn.Parameter(
            torch.as_tensor(component_width_multipliers, dtype=torch.float64).log(),
            requires_grad=bool(trainable_components),
        )
        self.component_logits = nn.Parameter(
            normalized_weights.log(), requires_grad=bool(trainable_components)
        )
        self.omega_bohr_inverse = float(omega_bohr_inverse)
        self.short_range_fraction = float(short_range_fraction)
        self.lr_switch_start_bohr = float(lr_switch_start_bohr)
        self.lr_switch_stop_bohr = float(lr_switch_stop_bohr)
        self.pair_cutoff_bohr = (
            None if pair_cutoff_bohr is None else float(pair_cutoff_bohr)
        )
        self.pair_cutoff_onset_fraction = float(pair_cutoff_onset_fraction)
        self.minimum_cell_volume = float(minimum_cell_volume)

    def _atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.species_atomic_numbers.device,
        )
        if numbers.ndim != 1:
            raise ValueError("atomic numbers must be a vector")
        matches = numbers[:, None] == self.species_atomic_numbers[None, :]
        if not torch.all(matches.any(dim=1)):
            missing = torch.unique(numbers[~matches.any(dim=1)]).tolist()
            raise ValueError(f"finite-cell model has no widths for species {missing}")
        return matches.to(torch.long).argmax(dim=1)

    @staticmethod
    def _batched_points(value: torch.Tensor, batch: int, points: int) -> torch.Tensor:
        if value.numel() == points:
            return value.reshape(1, points).expand(batch, -1)
        if value.numel() == batch * points:
            return value.reshape(batch, points)
        raise ValueError("point scalar array does not match the grid")

    def _cell_widths(
        self,
        atomic_grid_weights: torch.Tensor,
        topology: AnalyticGridExchangeTopology,
        atom_species: torch.Tensor,
        *,
        batch: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        raw_volume = self._batched_points(
            atomic_grid_weights, batch, topology.points
        ).to(device=device, dtype=dtype)
        point_species = torch.cat(
            [
                atom_species[atom].expand(size)
                for atom, size in enumerate(topology.atomic_grid_sizes)
            ]
        )
        scales = self.log_width_scales.exp().to(device=device, dtype=dtype)
        point_scale = scales.index_select(0, point_species)[None]
        if self.radial_log_width_offsets.numel():
            radial_shells: list[torch.Tensor] = []
            for atom, size in enumerate(topology.atomic_grid_sizes):
                species_index = int(atom_species[atom])
                expected = (
                    int(self.radial_shell_counts[species_index])
                    * self.angular_points_per_shell
                )
                if size != expected:
                    raise ValueError(
                        "atomic grid block is incompatible with configured radial shells: "
                        f"atom {atom} has {size} points, expected {expected}"
                    )
                radial_shells.append(
                    torch.arange(size, device=device, dtype=torch.long)
                    // self.angular_points_per_shell
                )
            point_radial_shell = torch.cat(radial_shells)
            radial_offsets = self.radial_log_width_offsets.to(
                device=device, dtype=dtype
            )[point_species, point_radial_shell]
            point_scale = point_scale * radial_offsets.exp()[None]
        length = raw_volume.abs().clamp_min(self.minimum_cell_volume).pow(1.0 / 3.0)
        return point_scale * length

    def _validate_inputs(
        self,
        density_matrix: torch.Tensor,
        ao: torch.Tensor,
        coordinates_bohr: torch.Tensor,
        grid_weights: torch.Tensor,
        atomic_grid_weights: torch.Tensor,
        atomic_grid_sizes: torch.Tensor,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        topology: AnalyticGridExchangeTopology | None,
    ) -> tuple[AnalyticGridExchangeTopology, torch.Tensor, torch.Tensor, torch.Tensor]:
        if density_matrix.ndim != 3 or density_matrix.shape[-1] != density_matrix.shape[-2]:
            raise ValueError("density matrix must have shape [B,AO,AO]")
        batch, orbitals, _ = density_matrix.shape
        if ao.ndim != 3 or ao.shape[0] != batch or ao.shape[2] != orbitals:
            raise ValueError("AO values must have shape [B,points,AO]")
        points = ao.shape[1]
        if coordinates_bohr.shape != (batch, points, 3):
            raise ValueError("coordinates must have shape [B,points,3]")
        atoms = int(torch.as_tensor(atomic_numbers).numel())
        if positions_bohr.shape != (batch, atoms, 3):
            raise ValueError("positions must have shape [B,atoms,3]")
        if topology is None:
            if batch != 1:
                raise ValueError("compile one shared topology explicitly for batched data")
            topology = compile_analytic_grid_exchange_topology(
                atomic_grid_sizes,
                positions_bohr[0],
                pair_cutoff_bohr=self.pair_cutoff_bohr,
            )
        topology.validate(atomic_grid_sizes, atoms)
        if topology.points != points:
            raise ValueError("topology point count and AO grid disagree")
        if topology.pair_cutoff_bohr != self.pair_cutoff_bohr:
            raise ValueError("topology and model physical pair cutoffs disagree")
        weights = self._batched_points(grid_weights, batch, points).to(density_matrix)
        atom_species = self._atom_species(atomic_numbers).to(device=density_matrix.device)
        widths = self._cell_widths(
            atomic_grid_weights,
            topology,
            atom_species,
            batch=batch,
            dtype=density_matrix.dtype,
            device=density_matrix.device,
        )
        return topology, weights, widths, atom_species

    def _pair_kernel(
        self,
        left_coordinates: torch.Tensor,
        right_coordinates: torch.Tensor,
        left_widths: torch.Tensor,
        right_widths: torch.Tensor,
        atom_distance: torch.Tensor,
    ) -> torch.Tensor:
        displacement = left_coordinates[:, :, None, :] - right_coordinates[:, None, :, :]
        component_scales = self.component_log_width_multipliers.exp().to(left_widths)
        component_weights = self.component_logits.softmax(dim=0).to(left_widths)
        full = displacement.new_zeros(displacement.shape[:-1])
        long_range = displacement.new_zeros(displacement.shape[:-1])
        for left_component in range(component_scales.numel()):
            for right_component in range(component_scales.numel()):
                coefficient = (
                    component_weights[left_component]
                    * component_weights[right_component]
                )
                left_component_widths = (
                    left_widths * component_scales[left_component]
                )
                right_component_widths = (
                    right_widths * component_scales[right_component]
                )
                full = full + coefficient * finite_cell_coulomb(
                    displacement,
                    left_component_widths,
                    right_component_widths,
                )
                long_range = long_range + coefficient * finite_cell_coulomb(
                    displacement,
                    left_component_widths,
                    right_component_widths,
                    omega_bohr_inverse=self.omega_bohr_inverse,
                )
        far_fraction = _c2_rising_switch(
            atom_distance,
            self.lr_switch_start_bohr,
            self.lr_switch_stop_bohr,
        )
        kernel = self.short_range_fraction * (full - long_range)
        kernel = kernel + (1.0 - far_fraction)[:, None, None] * long_range
        if self.pair_cutoff_bohr is not None:
            onset = self.pair_cutoff_onset_fraction * self.pair_cutoff_bohr
            kernel = kernel * _c2_falling_switch(
                atom_distance, onset, self.pair_cutoff_bohr
            )[:, None, None]
        return kernel

    def evaluate(
        self,
        density_matrix: torch.Tensor,
        ao: torch.Tensor,
        coordinates_bohr: torch.Tensor,
        grid_weights: torch.Tensor,
        atomic_grid_weights: torch.Tensor,
        atomic_grid_sizes: torch.Tensor,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        topology: AnalyticGridExchangeTopology | None = None,
        _compute_operator: bool = True,
    ) -> AnalyticGridExchangeEvaluation:
        """Evaluate the scalar and its analytic AO density derivative."""

        topology, weights, widths, _ = self._validate_inputs(
            density_matrix,
            ao,
            coordinates_bohr,
            grid_weights,
            atomic_grid_weights,
            atomic_grid_sizes,
            positions_bohr,
            atomic_numbers,
            topology,
        )
        density = 0.5 * (density_matrix + density_matrix.mT)
        values = ao.to(density)
        coordinates = coordinates_bohr.to(density)
        positions = positions_bohr.to(density)
        batch, _, orbitals = values.shape
        energy = density.new_zeros(batch)
        operator = density.new_zeros(batch, orbitals, orbitals)
        point_pair_scalars = 0

        # Reuse Phi P across all destination atom blocks.  The remaining work
        # is a sequence of bounded point-pair GEMMs, never a global P x P state.
        density_rows = values @ density
        for left_atom, right_atom in topology.atom_pairs:
            left_start, left_stop = topology.point_slices[left_atom]
            right_start, right_stop = topology.point_slices[right_atom]
            left_values = values[:, left_start:left_stop]
            right_values = values[:, right_start:right_stop]
            gamma = density_rows[:, left_start:left_stop] @ right_values.mT
            atom_distance = torch.linalg.vector_norm(
                positions[:, left_atom] - positions[:, right_atom], dim=-1
            )
            kernel = self._pair_kernel(
                coordinates[:, left_start:left_stop],
                coordinates[:, right_start:right_stop],
                widths[:, left_start:left_stop],
                widths[:, right_start:right_stop],
                atom_distance,
            )
            weighted = (
                weights[:, left_start:left_stop, None]
                * weights[:, None, right_start:right_stop]
                * kernel
            )
            action = weighted * gamma
            block_sum = torch.sum(action * gamma, dim=(-1, -2))
            if left_atom == right_atom:
                energy = energy - 0.5 * block_sum
                if _compute_operator:
                    operator = operator - left_values.mT @ action @ right_values
            else:
                energy = energy - block_sum
                if _compute_operator:
                    cross = left_values.mT @ action @ right_values
                    operator = operator - cross - cross.mT
            point_pair_scalars += (left_stop - left_start) * (
                right_stop - right_start
            )
        if _compute_operator:
            operator = 0.5 * (operator + operator.mT)
        return AnalyticGridExchangeEvaluation(
            energy=energy,
            operator=operator,
            atom_pairs=len(topology.atom_pairs),
            point_pair_scalars=point_pair_scalars,
            largest_point_pair_block=topology.largest_point_pair_block,
        )

    def forward(
        self,
        density_matrix: torch.Tensor,
        ao: torch.Tensor,
        coordinates_bohr: torch.Tensor,
        grid_weights: torch.Tensor,
        atomic_grid_weights: torch.Tensor,
        atomic_grid_sizes: torch.Tensor,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        topology: AnalyticGridExchangeTopology | None = None,
    ) -> torch.Tensor:
        return self.evaluate(
            density_matrix,
            ao,
            coordinates_bohr,
            grid_weights,
            atomic_grid_weights,
            atomic_grid_sizes,
            positions_bohr,
            atomic_numbers,
            topology=topology,
            _compute_operator=False,
        ).energy

    def hvp(
        self,
        density_perturbation: torch.Tensor,
        ao: torch.Tensor,
        coordinates_bohr: torch.Tensor,
        grid_weights: torch.Tensor,
        atomic_grid_weights: torch.Tensor,
        atomic_grid_sizes: torch.Tensor,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        topology: AnalyticGridExchangeTopology | None = None,
    ) -> torch.Tensor:
        """Apply the fixed-geometry exchange Hessian to ``delta P``."""

        return self.evaluate(
            density_perturbation,
            ao,
            coordinates_bohr,
            grid_weights,
            atomic_grid_weights,
            atomic_grid_sizes,
            positions_bohr,
            atomic_numbers,
            topology=topology,
        ).operator
