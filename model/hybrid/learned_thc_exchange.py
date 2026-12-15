"""Local signed dual-cell THC exchange on an atom-owned collocation chart.

The physical Gaussian-cell interaction is kept analytic.  A low-rank,
monopole-preserving transform changes each atom's collocation cells into
signed dual cells before the Coulomb interaction is applied.  For atom pair
``(A,B)`` the core is

``H_AB = diag(a_A) T_A G_AB T_B.T diag(a_B)``

with ``T_A = I + X_A Y_A.T`` and zero column sums in ``Y_A``.  The latter
condition makes every row of ``T_A`` sum to one exactly.  The block routines
below apply this expression in ``O(P^2 r)`` work rather than constructing the
dense transforms and paying ``O(P^3)`` work.

This module contains no RI or ERI machinery.  It is deliberately independent
of the controller used to produce ``X`` and ``Y``; the current element-shared
controller is an inexpensive feasibility baseline, while an equivariant
geometry controller can supply the same tensor contract later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from e3nn import o3
import torch
from torch import nn

from model.nao.solid_harmonics import real_spherical_harmonics


__all__ = [
    "AtomLocalDualTHCContext",
    "LocalAOAtomLocalDualTHCContext",
    "ElementNormalizedGridWeights",
    "ElementSlotGridWeights",
    "ElementSlotReferenceWeights",
    "EnvironmentElementSlotGridWeights",
    "ElementSlotCellWidths",
    "ElementSharedLowRankDualizer",
    "PerAtomLowRankDualizer",
    "PerAtomSO3RadialAngularDualizer",
    "EquiformerSO3RadialAngularDualizer",
    "EquivariantEquiformerSO3RadialAngularDualizer",
    "MessagePassingSO3RadialAngularDualizer",
    "EnvironmentSO3RadialAngularDualizer",
    "NeighborFieldSO3RadialAngularDualizer",
    "PairLocalRadialCoreScale",
    "PairLocalSO3CoreCorrection",
    "PairLocalAxialCoreCorrection",
    "EnvironmentPairLocalAxialCoreCorrection",
    "SO3InvariantRadialAngularDualizer",
    "apply_combined_low_rank_dualization",
    "apply_low_rank_dualization",
    "monopole_preserving_right_modes",
]


class ElementNormalizedGridWeights(nn.Module):
    r"""Normalize conservative atom-local grid coarsening by element.

    The input is obtained by transferring every full molecular quadrature
    cell to an atom-owned compact node.  This module keeps that spatial
    pattern, normalizes it independently on every atom, and learns only the
    positive total row weight for each chemical element::

        a_Ap = q_Z * w_Ap / sum_p(w_Ap).

    Consequently the runtime operation is a local reduction and scale, not a
    geometry network or linear solve.  The same element parameters apply to
    every molecule and the geometry derivatives come entirely from the
    underlying conservative molecular grid.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        initial_target_sums: torch.Tensor,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        target = torch.as_tensor(initial_target_sums, dtype=torch.float32)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if target.shape != species.shape or not torch.all(target > 0.0):
            raise ValueError("initial target sums must be positive and match species")
        self.register_buffer("species_atomic_numbers", species)
        self.log_target_sums = nn.Parameter(target.log())

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        coarsened_weights: torch.Tensor,
    ) -> torch.Tensor:
        if atomic_numbers.ndim != 1 or coarsened_weights.ndim != 2:
            raise ValueError("expected atomic numbers [A] and coarsened weights [A,P]")
        if coarsened_weights.shape[0] != atomic_numbers.numel():
            raise ValueError("atomic numbers and grid weights disagree on atom count")
        matches = (
            atomic_numbers.to(self.species_atomic_numbers.device)[:, None]
            == self.species_atomic_numbers[None, :]
        )
        if not torch.all(matches.any(dim=1)):
            raise ValueError("grid-weight normalizer encountered an unsupported species")
        species = matches.to(torch.long).argmax(dim=1)
        totals = self.log_target_sums.exp().index_select(0, species).to(coarsened_weights)
        normalized = coarsened_weights / coarsened_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0e-20)
        return normalized * totals[:, None]


class ElementSlotGridWeights(nn.Module):
    r"""Element-shared analytic reweighting of a coarsened molecular grid.

    Every selected atom-local slot receives one learned coefficient shared by
    all atoms of the same element.  At runtime the coefficients simply
    multiply conservative weights coarsened from the live ML-XC grid.  The
    rule therefore has no molecule-sized parameters, geometry network, or
    iterative solve, while retaining smooth molecular-grid derivatives.

    Signed coefficients are intentional: the compact rule is a fitted
    operator quadrature rather than a positive volume partition.  The
    long-range exchange asymptote is supplied separately by the analytic
    multipole branch.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        initial_slot_scales: torch.Tensor,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        scales = torch.as_tensor(initial_slot_scales, dtype=torch.float32)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if scales.ndim != 2 or scales.shape[0] != species.numel():
            raise ValueError("slot scales must have shape [species,points]")
        if not torch.isfinite(scales).all():
            raise ValueError("slot scales must be finite")
        self.register_buffer("species_atomic_numbers", species)
        self.slot_scales = nn.Parameter(scales.clone())

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        coarsened_weights: torch.Tensor,
    ) -> torch.Tensor:
        if atomic_numbers.ndim != 1 or coarsened_weights.ndim != 2:
            raise ValueError("expected atomic numbers [A] and coarsened weights [A,P]")
        if coarsened_weights.shape[0] != atomic_numbers.numel():
            raise ValueError("atomic numbers and grid weights disagree on atom count")
        if coarsened_weights.shape[1] != self.slot_scales.shape[1]:
            raise ValueError("coarsened grid and learned rule disagree on slot count")
        matches = (
            atomic_numbers.to(self.species_atomic_numbers.device)[:, None]
            == self.species_atomic_numbers[None, :]
        )
        if not torch.all(matches.any(dim=1)):
            raise ValueError("slot grid encountered an unsupported species")
        species = matches.to(torch.long).argmax(dim=1)
        return coarsened_weights * self.slot_scales.index_select(0, species).to(
            coarsened_weights
        )


class ElementSlotReferenceWeights(nn.Module):
    r"""A compact learned atomic quadrature with fixed element/slot weights.

    Grid coordinates and AO values still move smoothly with the nuclei.  Only
    the quadrature coefficients are shared constants for each element and
    atom-local slot.  This removes both the P192 overlap solve and the
    geometry-conditioned row-weight network from energy, operator, force, and
    HVP evaluation.  The parameter count is ``species * points_per_atom`` and
    is independent of molecular size.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        initial_weights: torch.Tensor,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        weights = torch.as_tensor(initial_weights, dtype=torch.float32)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if weights.ndim != 2 or weights.shape[0] != species.numel():
            raise ValueError("reference weights must have shape [species,points]")
        if not torch.isfinite(weights).all():
            raise ValueError("reference weights must be finite")
        self.register_buffer("species_atomic_numbers", species)
        self.weights = nn.Parameter(weights.clone())

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        if atomic_numbers.ndim != 1:
            raise ValueError("atomic numbers must have shape [atoms]")
        matches = (
            atomic_numbers.to(self.species_atomic_numbers.device)[:, None]
            == self.species_atomic_numbers[None, :]
        )
        if not torch.all(matches.any(dim=1)):
            raise ValueError("reference grid encountered an unsupported species")
        species = matches.to(torch.long).argmax(dim=1)
        return self.weights.index_select(0, species)


class EnvironmentElementSlotGridWeights(nn.Module):
    r"""Compact atomic grid weights modulated by an analytic neighbor field.

    A fixed element/slot rule is multiplied by a bounded scalar field built
    from complete rotation-invariant combinations of neighbor separation,
    the angle between a grid point and the neighbor bond, and point radius.
    Parameters are shared by central/neighbor element pair.  The correction
    is exactly zero at initialization and value/first derivative vanish at a
    strict cutoff.  Production can replace the dense diagnostic pair list by
    the usual local neighbor list without changing the expression.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        initial_weights: torch.Tensor,
        *,
        separation_radial_channels: int = 8,
        point_radial_channels: int = 4,
        maximum_angular: int = 2,
        cutoff_bohr: float = 15.117808996,
        point_radial_scale_bohr: float = 4.0,
        maximum_relative_change: float = 2.0,
        slot_specific: bool = False,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        weights = torch.as_tensor(initial_weights, dtype=torch.float32)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if weights.ndim != 2 or weights.shape[0] != species.numel():
            raise ValueError("reference weights must have shape [species,points]")
        if min(separation_radial_channels, point_radial_channels) < 1:
            raise ValueError("environment radial channel counts must be positive")
        if maximum_angular < 0:
            raise ValueError("maximum angular degree must be nonnegative")
        if min(cutoff_bohr, point_radial_scale_bohr, maximum_relative_change) <= 0.0:
            raise ValueError("environment grid scales must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.register_buffer(
            "separation_centres",
            torch.linspace(0.0, float(cutoff_bohr), int(separation_radial_channels)),
        )
        self.base_weights = nn.Parameter(weights.clone())
        self.environment_coefficients = nn.Parameter(
            torch.zeros(
                (
                    len(species),
                    len(species),
                    int(separation_radial_channels),
                    int(maximum_angular) + 1,
                    weights.shape[1],
                )
                if slot_specific
                else (
                    len(species),
                    len(species),
                    int(separation_radial_channels),
                    int(maximum_angular) + 1,
                    int(point_radial_channels),
                )
            )
        )
        self.separation_radial_channels = int(separation_radial_channels)
        self.point_radial_channels = int(point_radial_channels)
        self.maximum_angular = int(maximum_angular)
        self.cutoff_bohr = float(cutoff_bohr)
        self.point_radial_scale_bohr = float(point_radial_scale_bohr)
        self.maximum_relative_change = float(maximum_relative_change)
        self.slot_specific = bool(slot_specific)

    def _species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        matches = (
            atomic_numbers.to(self.species_atomic_numbers.device)[:, None]
            == self.species_atomic_numbers[None, :]
        )
        if atomic_numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("environment grid encountered an unsupported species")
        return matches.to(torch.long).argmax(dim=1)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> torch.Tensor:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        atoms = point_coordinates.shape[0]
        if atom_positions.shape != (atoms, 3) or atomic_numbers.shape != (atoms,):
            raise ValueError("environment grid inputs disagree on atom count")
        species = self._species(atomic_numbers)
        one_hot = torch.nn.functional.one_hot(
            species, num_classes=len(self.species_atomic_numbers)
        ).to(point_coordinates)
        pair = atom_positions[None, :, :] - atom_positions[:, None, :]
        squared = pair.square().sum(dim=-1)
        diagonal = torch.eye(atoms, dtype=torch.bool, device=pair.device)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        axis = pair / distance.clamp_min(1.0e-12)[..., None]
        spacing = self.cutoff_bohr / max(self.separation_radial_channels - 1, 1)
        separation = torch.exp(
            -0.5
            * (
                (distance[..., None] - self.separation_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        )
        coordinate = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            (distance < self.cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        separation = separation * envelope[..., None]

        local = point_coordinates - atom_positions[:, None, :].to(point_coordinates)
        radius = torch.linalg.vector_norm(local, dim=-1)
        cosine = torch.einsum("apd,abd->abp", local, axis) / radius.clamp_min(
            1.0e-12
        )[:, None, :]
        angular = _legendre_values(self.maximum_angular, cosine.clamp(-1.0, 1.0))
        radial_coordinate = radius / (radius + self.point_radial_scale_bohr)
        if self.point_radial_channels == 1:
            point_radial = torch.ones_like(radial_coordinate)[..., None]
        else:
            centres = torch.linspace(
                0.0,
                1.0,
                self.point_radial_channels,
                dtype=radius.dtype,
                device=radius.device,
            )
            point_spacing = 1.0 / (self.point_radial_channels - 1)
            point_radial = torch.exp(
                -0.5
                * ((radial_coordinate[..., None] - centres) / point_spacing).square()
            )
            point_radial = point_radial / point_radial.square().sum(
                dim=-1, keepdim=True
            ).sqrt().clamp_min(1.0e-12)
        coefficients = self.environment_coefficients.index_select(0, species).to(
            point_coordinates
        )
        if self.slot_specific:
            field = torch.einsum(
                "abk,bs,abpl,asklp->ap",
                separation,
                one_hot,
                angular,
                coefficients,
            )
        else:
            field = torch.einsum(
                "abk,bs,abpl,apq,asklq->ap",
                separation,
                one_hot,
                angular,
                point_radial,
                coefficients,
            )
        multiplier = 1.0 + self.maximum_relative_change * torch.tanh(field)
        return self.base_weights.index_select(0, species).to(point_coordinates) * multiplier


class ElementSlotCellWidths(nn.Module):
    r"""Bounded element/slot multipliers for analytic finite-cell widths."""

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        points_per_atom: int,
        *,
        maximum_log_multiplier: float = 2.0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0 or points_per_atom < 1:
            raise ValueError("cell-width species and point count must be nonempty")
        if maximum_log_multiplier <= 0.0:
            raise ValueError("maximum log width multiplier must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.logit_offsets = nn.Parameter(
            torch.zeros(len(species), int(points_per_atom))
        )
        self.maximum_log_multiplier = float(maximum_log_multiplier)

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        matches = (
            atomic_numbers.to(self.species_atomic_numbers.device)[:, None]
            == self.species_atomic_numbers[None, :]
        )
        if atomic_numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("cell-width model encountered an unsupported species")
        species = matches.to(torch.long).argmax(dim=1)
        offsets = self.logit_offsets.index_select(0, species)
        return torch.exp(self.maximum_log_multiplier * torch.tanh(offsets))


def _legendre_values(maximum_degree: int, cosine: torch.Tensor) -> torch.Tensor:
    """Return ``P_l(cosine)`` for ``l=0..maximum_degree``."""

    values = [torch.ones_like(cosine)]
    if maximum_degree >= 1:
        values.append(cosine)
    for degree in range(2, maximum_degree + 1):
        values.append(
            (
                (2 * degree - 1) * cosine * values[-1]
                - (degree - 1) * values[-2]
            )
            / degree
        )
    return torch.stack(values, dim=-1)


class PairLocalRadialCoreScale(nn.Module):
    r"""Short-range, element-shared radial correction to atom-pair cores.

    The returned factor multiplies an already assembled unordered atom-pair
    block.  It is identically one for onsite blocks and outside ``cutoff``.
    Within the cutoff a shared network sees only the unordered element pair
    and a smooth radial expansion.  Thus the correction is rotationally and
    permutation invariant, has an exact finite range, and is initialized as
    the identity.  It changes a density-quadratic core rather than adding a
    geometry-only energy term.

    This deliberately small controller is a diagnostic for geometry-force
    information missing from atom-local dualization.  Its bounded multiplier
    keeps the pilot close to the electronically qualified parent core.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        *,
        radial_channels: int = 12,
        hidden_channels: int = 32,
        layers: int = 2,
        cutoff_bohr: float = 15.117808996,
        maximum_log_scale: float = 0.5,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if min(radial_channels, hidden_channels, layers) < 1:
            raise ValueError("pair controller dimensions must be positive")
        if cutoff_bohr <= 0.0 or maximum_log_scale <= 0.0:
            raise ValueError("pair cutoff and maximum log scale must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.register_buffer(
            "radial_centres",
            torch.linspace(0.0, float(cutoff_bohr), int(radial_channels)),
        )
        self.radial_channels = int(radial_channels)
        self.hidden_channels = int(hidden_channels)
        self.layers = int(layers)
        self.cutoff_bohr = float(cutoff_bohr)
        self.maximum_log_scale = float(maximum_log_scale)
        input_channels = 2 * len(species) + self.radial_channels
        modules: list[nn.Module] = [
            nn.Linear(input_channels, self.hidden_channels),
            nn.SiLU(),
        ]
        for _ in range(self.layers - 1):
            modules.extend(
                (nn.Linear(self.hidden_channels, self.hidden_channels), nn.SiLU())
            )
        output = nn.Linear(self.hidden_channels, 1)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        modules.append(output)
        self.network = nn.Sequential(*modules)

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.species_atomic_numbers.device,
        )
        matches = numbers[:, None] == self.species_atomic_numbers[None, :]
        if numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("pair controller encountered an unsupported species")
        return matches.to(torch.long).argmax(dim=1)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        left_atom: torch.Tensor,
        right_atom: torch.Tensor,
    ) -> torch.Tensor:
        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atoms,3]")
        if left_atom.shape != right_atom.shape or left_atom.ndim != 1:
            raise ValueError("pair atom indices must be equal-length vectors")
        species = self.atom_species(atomic_numbers)
        one_hot = torch.nn.functional.one_hot(
            species, num_classes=len(self.species_atomic_numbers)
        ).to(positions)
        left_hot = one_hot.index_select(0, left_atom)
        right_hot = one_hot.index_select(0, right_atom)
        # Sum and product are invariant to exchanging the endpoints and still
        # uniquely identify every unordered element-pair type.
        pair_species = torch.cat(
            (left_hot + right_hot, left_hot * right_hot), dim=-1
        )
        displacement = positions.index_select(0, left_atom) - positions.index_select(
            0, right_atom
        )
        diagonal = left_atom == right_atom
        squared = displacement.square().sum(dim=-1)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        spacing = self.cutoff_bohr / max(self.radial_channels - 1, 1)
        radial = torch.exp(
            -0.5
            * (
                (distance[:, None] - self.radial_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        )
        coordinate = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            (distance < self.cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        features = torch.cat((pair_species, radial * envelope[:, None]), dim=-1)
        raw = self.network(features.to(self.network[0].weight.dtype)).flatten().to(
            distance
        )
        log_scale = self.maximum_log_scale * torch.tanh(raw) * envelope
        return torch.exp(log_scale)


class PairLocalSO3CoreCorrection(nn.Module):
    r"""Finite-range SO(3)-scalar low-rank correction to pair THC blocks.

    For every non-onsite atom pair this module constructs atom-centred radial
    and complete spherical-harmonic modes ``U_Al`` and applies

    ``dH_AB = sum_lm U_Alm W_ZAZB,l(R_AB) U_Blm.T``.

    The element-pair radial matrices are shared over molecules.  Exchanging
    pair endpoints transposes ``W``; complete magnetic multiplets make the
    correction invariant to global rotation.  A compact polynomial envelope
    makes both the value and first derivative vanish at ``cutoff``.  This is
    a geometry-conditioned *quadratic electronic core*, never an additive
    geometry-only energy.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        *,
        mode_radial_channels: int = 3,
        maximum_angular: int = 2,
        separation_radial_channels: int = 8,
        radial_scale_bohr: float = 4.0,
        cutoff_bohr: float = 7.558904498,
        coefficient_scale: float = 1.0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if min(mode_radial_channels, separation_radial_channels) < 1:
            raise ValueError("radial channel counts must be positive")
        if maximum_angular < 0:
            raise ValueError("maximum angular degree must be nonnegative")
        if min(radial_scale_bohr, cutoff_bohr, coefficient_scale) <= 0.0:
            raise ValueError("radial scales and coefficient scale must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.mode_radial_channels = int(mode_radial_channels)
        self.maximum_angular = int(maximum_angular)
        self.separation_radial_channels = int(separation_radial_channels)
        self.radial_scale_bohr = float(radial_scale_bohr)
        self.cutoff_bohr = float(cutoff_bohr)
        self.coefficient_scale = float(coefficient_scale)
        species_count = len(species)
        pair_lookup = torch.empty(species_count, species_count, dtype=torch.long)
        pair_type = 0
        for left in range(species_count):
            for right in range(left, species_count):
                pair_lookup[left, right] = pair_type
                pair_lookup[right, left] = pair_type
                pair_type += 1
        self.register_buffer("pair_type_lookup", pair_lookup)
        self.register_buffer(
            "separation_centres",
            torch.linspace(0.0, self.cutoff_bohr, self.separation_radial_channels),
        )
        # The zero tensor is exactly the qualified parent core while retaining
        # a nonzero first derivative for every correction coefficient.
        self.coefficients = nn.Parameter(
            torch.zeros(
                pair_type,
                self.maximum_angular + 1,
                self.separation_radial_channels,
                self.mode_radial_channels,
                self.mode_radial_channels,
            )
        )

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.species_atomic_numbers.device,
        )
        matches = numbers[:, None] == self.species_atomic_numbers[None, :]
        if numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("pair correction encountered an unsupported species")
        return matches.to(torch.long).argmax(dim=1)

    def _point_radial(self, radius: torch.Tensor) -> torch.Tensor:
        coordinate = radius / (radius + self.radial_scale_bohr)
        if self.mode_radial_channels == 1:
            return torch.ones_like(coordinate)[..., None]
        centres = torch.linspace(
            0.0,
            1.0,
            self.mode_radial_channels,
            dtype=radius.dtype,
            device=radius.device,
        )
        spacing = 1.0 / (self.mode_radial_channels - 1)
        values = torch.exp(-0.5 * ((coordinate[..., None] - centres) / spacing).square())
        return values / values.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(
            1.0e-12
        )

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        point_coordinates: torch.Tensor,
        left_atom: torch.Tensor,
        right_atom: torch.Tensor,
        row_weights: torch.Tensor,
    ) -> torch.Tensor:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("positions and point ownership disagree")
        if row_weights.shape != point_coordinates.shape[:2]:
            raise ValueError("row weights and point coordinates disagree")
        displacement = point_coordinates - positions[:, None, :].to(point_coordinates)
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        point_radial = self._point_radial(radius)
        species = self.atom_species(atomic_numbers)
        left_species = species.index_select(0, left_atom)
        right_species = species.index_select(0, right_atom)
        pair_type = self.pair_type_lookup[left_species, right_species]
        pair_displacement = positions.index_select(0, left_atom) - positions.index_select(
            0, right_atom
        )
        diagonal = left_atom == right_atom
        squared = pair_displacement.square().sum(dim=-1)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        spacing = self.cutoff_bohr / max(self.separation_radial_channels - 1, 1)
        separation = torch.exp(
            -0.5
            * (
                (distance[:, None] - self.separation_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        )
        coordinate = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            (distance < self.cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        separation = separation * envelope[:, None]
        selected = self.coefficients.index_select(0, pair_type).to(point_coordinates)
        radial_matrix = torch.einsum("pk,plkab->plab", separation, selected)
        reverse = left_species > right_species
        radial_matrix = torch.where(
            reverse[:, None, None, None], radial_matrix.mT, radial_matrix
        )
        same_species = left_species == right_species
        radial_matrix = torch.where(
            same_species[:, None, None, None],
            0.5 * (radial_matrix + radial_matrix.mT),
            radial_matrix,
        )
        correction = point_coordinates.new_zeros(
            left_atom.numel(), point_coordinates.shape[1], point_coordinates.shape[1]
        )
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(point_radial)
            modes = point_radial[..., :, None] * harmonic[..., None, :]
            left_modes = modes.index_select(0, left_atom)
            right_modes = modes.index_select(0, right_atom)
            correction = correction + torch.einsum(
                "piam,pab,pjbm->pij",
                left_modes,
                radial_matrix[:, angular],
                right_modes,
            )
        weight_left = row_weights.index_select(0, left_atom)
        weight_right = row_weights.index_select(0, right_atom)
        return (
            self.coefficient_scale
            * weight_left[:, :, None]
            * correction
            * weight_right[:, None, :]
        )


class PairLocalAxialCoreCorrection(nn.Module):
    r"""Bond-axis-aware finite-range correction to grid THC pair blocks.

    Atom-local point modes are radial functions times Legendre polynomials of
    the angle to the pair axis.  These modes are invariant to global rotation
    but, unlike an isotropic addition-theorem correction, retain how each
    collocation point is oriented relative to the bond.  A shared matrix for
    each unordered element pair and separation gives a small, transferable
    penetration-core model.  Endpoint exchange transposes that matrix exactly.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        *,
        mode_radial_channels: int = 4,
        axial_angular_channels: int = 4,
        separation_radial_channels: int = 8,
        radial_scale_bohr: float = 4.0,
        cutoff_bohr: float = 7.558904498,
        coefficient_scale: float = 1.0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if min(
            mode_radial_channels,
            axial_angular_channels,
            separation_radial_channels,
        ) < 1:
            raise ValueError("axial core channel counts must be positive")
        if min(radial_scale_bohr, cutoff_bohr, coefficient_scale) <= 0.0:
            raise ValueError("axial core scales must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.mode_radial_channels = int(mode_radial_channels)
        self.axial_angular_channels = int(axial_angular_channels)
        self.separation_radial_channels = int(separation_radial_channels)
        self.radial_scale_bohr = float(radial_scale_bohr)
        self.cutoff_bohr = float(cutoff_bohr)
        self.coefficient_scale = float(coefficient_scale)
        count = len(species)
        lookup = torch.empty(count, count, dtype=torch.long)
        pair_type = 0
        for left in range(count):
            for right in range(left, count):
                lookup[left, right] = pair_type
                lookup[right, left] = pair_type
                pair_type += 1
        self.register_buffer("pair_type_lookup", lookup)
        self.register_buffer(
            "separation_centres",
            torch.linspace(0.0, self.cutoff_bohr, self.separation_radial_channels),
        )
        modes = self.mode_radial_channels * self.axial_angular_channels
        self.coefficients = nn.Parameter(
            torch.zeros(pair_type, self.separation_radial_channels, modes, modes)
        )

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.species_atomic_numbers.device,
        )
        matches = numbers[:, None] == self.species_atomic_numbers[None, :]
        if numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("axial core encountered an unsupported species")
        return matches.to(torch.long).argmax(dim=1)

    def _point_radial(self, radius: torch.Tensor) -> torch.Tensor:
        coordinate = radius / (radius + self.radial_scale_bohr)
        if self.mode_radial_channels == 1:
            return torch.ones_like(coordinate)[..., None]
        centres = torch.linspace(
            0.0,
            1.0,
            self.mode_radial_channels,
            dtype=radius.dtype,
            device=radius.device,
        )
        spacing = 1.0 / (self.mode_radial_channels - 1)
        values = torch.exp(-0.5 * ((coordinate[..., None] - centres) / spacing).square())
        return values / values.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(
            1.0e-12
        )

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        point_coordinates: torch.Tensor,
        left_atom: torch.Tensor,
        right_atom: torch.Tensor,
        row_weights: torch.Tensor,
    ) -> torch.Tensor:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("positions and point ownership disagree")
        if row_weights.shape != point_coordinates.shape[:2]:
            raise ValueError("row weights and point coordinates disagree")
        local = point_coordinates - positions[:, None, :].to(point_coordinates)
        local_radius = torch.linalg.vector_norm(local, dim=-1)
        point_radial = self._point_radial(local_radius)
        pair_vector = positions.index_select(0, right_atom) - positions.index_select(
            0, left_atom
        )
        diagonal = left_atom == right_atom
        squared = pair_vector.square().sum(dim=-1)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        axis = pair_vector / distance.clamp_min(1.0e-12)[:, None]
        local_left = local.index_select(0, left_atom)
        local_right = local.index_select(0, right_atom)
        radius_left = local_radius.index_select(0, left_atom)
        radius_right = local_radius.index_select(0, right_atom)
        cosine_left = torch.einsum("pij,pj->pi", local_left, axis) / radius_left.clamp_min(
            1.0e-12
        )
        # The right endpoint's outward pair axis is the opposite vector.
        cosine_right = -torch.einsum("pij,pj->pi", local_right, axis) / radius_right.clamp_min(
            1.0e-12
        )
        angular_left = _legendre_values(
            self.axial_angular_channels - 1, cosine_left.clamp(-1.0, 1.0)
        )
        angular_right = _legendre_values(
            self.axial_angular_channels - 1, cosine_right.clamp(-1.0, 1.0)
        )
        modes_left = (
            point_radial.index_select(0, left_atom)[..., :, None]
            * angular_left[..., None, :]
        ).flatten(start_dim=-2)
        modes_right = (
            point_radial.index_select(0, right_atom)[..., :, None]
            * angular_right[..., None, :]
        ).flatten(start_dim=-2)
        spacing = self.cutoff_bohr / max(self.separation_radial_channels - 1, 1)
        separation = torch.exp(
            -0.5
            * (
                (distance[:, None] - self.separation_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        )
        coordinate = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            (distance < self.cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        separation = separation * envelope[:, None]
        species = self.atom_species(atomic_numbers)
        left_species = species.index_select(0, left_atom)
        right_species = species.index_select(0, right_atom)
        pair_type = self.pair_type_lookup[left_species, right_species]
        selected = self.coefficients.index_select(0, pair_type).to(point_coordinates)
        matrix = torch.einsum("pk,pkab->pab", separation, selected)
        reverse = left_species > right_species
        matrix = torch.where(reverse[:, None, None], matrix.mT, matrix)
        same_species = left_species == right_species
        matrix = torch.where(
            same_species[:, None, None], 0.5 * (matrix + matrix.mT), matrix
        )
        correction = torch.einsum(
            "pia,pab,pjb->pij", modes_left, matrix, modes_right
        )
        weight_left = row_weights.index_select(0, left_atom)
        weight_right = row_weights.index_select(0, right_atom)
        return (
            self.coefficient_scale
            * weight_left[:, :, None]
            * correction
            * weight_right[:, None, :]
        )


class EnvironmentPairLocalAxialCoreCorrection(nn.Module):
    r"""Environment-conditioned noncommuting basis for a local THC ``Z``.

    The point modes are radial functions times powers along the atom-pair
    axis.  A small invariant local-environment network predicts coefficients
    of shared, generally noncommuting matrices in that mode space::

        dH_AB = U_A [sum_k a_AB,k(R) B_ZAZB,k] U_B.T.

    The endpoint environments enter only through their sum and squared
    difference, making the coefficients invariant to endpoint exchange.  A
    heteroelement pair uses a canonical element orientation and transposes
    its matrix when that orientation is reversed; homoelement matrices are
    symmetrized.  Consequently ``dH_BA = dH_AB.T`` exactly.  Both the pair
    correction and its first derivative vanish at the strict cutoff.

    This is a learned, geometry-dependent *electronic core*.  It is used
    inside the same density-quadratic scalar as the analytic core and never
    adds a geometry-only energy or force correction.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        *,
        mode_radial_channels: int = 6,
        axial_angular_channels: int = 5,
        matrix_basis_channels: int = 8,
        separation_radial_channels: int = 8,
        environment_radial_channels: int = 8,
        hidden_channels: int = 48,
        layers: int = 2,
        radial_scale_bohr: float = 4.0,
        cutoff_bohr: float = 7.558904498,
        environment_cutoff_bohr: float = 15.117808996,
        coefficient_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if min(
            mode_radial_channels,
            axial_angular_channels,
            matrix_basis_channels,
            separation_radial_channels,
            environment_radial_channels,
            hidden_channels,
            layers,
        ) < 1:
            raise ValueError("environment axial-core dimensions must be positive")
        if min(
            radial_scale_bohr,
            cutoff_bohr,
            environment_cutoff_bohr,
            coefficient_scale,
        ) <= 0.0:
            raise ValueError("environment axial-core scales must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.mode_radial_channels = int(mode_radial_channels)
        self.axial_angular_channels = int(axial_angular_channels)
        self.matrix_basis_channels = int(matrix_basis_channels)
        self.separation_radial_channels = int(separation_radial_channels)
        self.environment_radial_channels = int(environment_radial_channels)
        self.hidden_channels = int(hidden_channels)
        self.layers = int(layers)
        self.radial_scale_bohr = float(radial_scale_bohr)
        self.cutoff_bohr = float(cutoff_bohr)
        self.environment_cutoff_bohr = float(environment_cutoff_bohr)
        self.coefficient_scale = float(coefficient_scale)
        count = len(species)
        lookup = torch.empty(count, count, dtype=torch.long)
        pair_type = 0
        for left in range(count):
            for right in range(left, count):
                lookup[left, right] = pair_type
                lookup[right, left] = pair_type
                pair_type += 1
        self.register_buffer("pair_type_lookup", lookup)
        self.register_buffer(
            "separation_centres",
            torch.linspace(0.0, self.cutoff_bohr, self.separation_radial_channels),
        )
        self.register_buffer(
            "environment_centres",
            torch.linspace(
                0.0, self.environment_cutoff_bohr, self.environment_radial_channels
            ),
        )
        modes = self.mode_radial_channels * self.axial_angular_channels
        generator = torch.Generator().manual_seed(int(seed))
        self.matrix_basis = nn.Parameter(
            torch.randn(
                pair_type,
                self.matrix_basis_channels,
                modes,
                modes,
                generator=generator,
            )
            / modes**0.5
        )
        environment_channels = count * self.environment_radial_channels
        input_channels = (
            2 * count
            + self.separation_radial_channels
            + 2 * environment_channels
        )
        modules: list[nn.Module] = [
            nn.Linear(input_channels, self.hidden_channels),
            nn.SiLU(),
        ]
        for _ in range(self.layers - 1):
            modules.extend(
                (nn.Linear(self.hidden_channels, self.hidden_channels), nn.SiLU())
            )
        output = nn.Linear(self.hidden_channels, self.matrix_basis_channels)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        modules.append(output)
        self.coefficient_network = nn.Sequential(*modules)

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.species_atomic_numbers.device,
        )
        matches = numbers[:, None] == self.species_atomic_numbers[None, :]
        if numbers.ndim != 1 or not torch.all(matches.any(dim=1)):
            raise ValueError("environment axial core encountered an unsupported species")
        return matches.to(torch.long).argmax(dim=1)

    @staticmethod
    def _smooth_envelope(distance: torch.Tensor, cutoff: float) -> torch.Tensor:
        coordinate = (distance / cutoff).clamp(0.0, 1.0)
        return torch.where(
            distance < cutoff,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )

    def _radial_basis(
        self, value: torch.Tensor, centres: torch.Tensor, cutoff: float
    ) -> torch.Tensor:
        spacing = cutoff / max(centres.numel() - 1, 1)
        return torch.exp(
            -0.5
            * ((value[..., None] - centres.to(value)) / max(spacing, 1.0e-6)).square()
        )

    def _point_radial(self, radius: torch.Tensor) -> torch.Tensor:
        coordinate = radius / (radius + self.radial_scale_bohr)
        if self.mode_radial_channels == 1:
            return torch.ones_like(coordinate)[..., None]
        centres = torch.linspace(
            0.0,
            1.0,
            self.mode_radial_channels,
            dtype=radius.dtype,
            device=radius.device,
        )
        spacing = 1.0 / (self.mode_radial_channels - 1)
        values = torch.exp(-0.5 * ((coordinate[..., None] - centres) / spacing).square())
        return values / values.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(
            1.0e-12
        )

    def _environment(
        self, atomic_numbers: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        atoms = positions.shape[0]
        displacement = positions[:, None, :] - positions[None, :, :]
        squared = displacement.square().sum(dim=-1)
        diagonal = torch.eye(atoms, dtype=torch.bool, device=positions.device)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        radial = self._radial_basis(
            distance, self.environment_centres, self.environment_cutoff_bohr
        )
        envelope = self._smooth_envelope(distance, self.environment_cutoff_bohr)
        radial = radial * torch.where(diagonal, torch.zeros_like(envelope), envelope)[
            ..., None
        ]
        species = self.atom_species(atomic_numbers)
        one_hot = torch.nn.functional.one_hot(
            species, num_classes=len(self.species_atomic_numbers)
        ).to(radial)
        return torch.einsum("abr,bs->asr", radial, one_hot).flatten(start_dim=-2)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        point_coordinates: torch.Tensor,
        left_atom: torch.Tensor,
        right_atom: torch.Tensor,
        row_weights: torch.Tensor,
    ) -> torch.Tensor:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("positions and point ownership disagree")
        if row_weights.shape != point_coordinates.shape[:2]:
            raise ValueError("row weights and point coordinates disagree")
        species = self.atom_species(atomic_numbers)
        left_species = species.index_select(0, left_atom)
        right_species = species.index_select(0, right_atom)
        pair_type = self.pair_type_lookup[left_species, right_species]
        diagonal = left_atom == right_atom
        pair_vector = positions.index_select(0, right_atom) - positions.index_select(
            0, left_atom
        )
        squared = pair_vector.square().sum(dim=-1)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        axis = pair_vector / distance.clamp_min(1.0e-12)[:, None]
        envelope = torch.where(
            diagonal,
            torch.zeros_like(distance),
            self._smooth_envelope(distance, self.cutoff_bohr),
        )
        separation = self._radial_basis(
            distance, self.separation_centres, self.cutoff_bohr
        ) * envelope[:, None]

        one_hot = torch.nn.functional.one_hot(
            species, num_classes=len(self.species_atomic_numbers)
        ).to(positions)
        left_hot = one_hot.index_select(0, left_atom)
        right_hot = one_hot.index_select(0, right_atom)
        pair_species = torch.cat((left_hot + right_hot, left_hot * right_hot), dim=-1)
        environment = self._environment(atomic_numbers, positions)
        left_environment = environment.index_select(0, left_atom)
        right_environment = environment.index_select(0, right_atom)
        pair_environment = torch.cat(
            (
                left_environment + right_environment,
                (left_environment - right_environment).square(),
            ),
            dim=-1,
        )
        features = torch.cat((pair_species, separation, pair_environment), dim=-1)
        coefficients = self.coefficient_network(
            features.to(self.coefficient_network[0].weight.dtype)
        ).to(point_coordinates)
        coefficients = coefficients * envelope[:, None]
        basis = self.matrix_basis.index_select(0, pair_type).to(point_coordinates)
        matrix = torch.einsum("pk,pkab->pab", coefficients, basis)
        reverse = left_species > right_species
        matrix = torch.where(reverse[:, None, None], matrix.mT, matrix)
        same_species = left_species == right_species
        matrix = torch.where(
            same_species[:, None, None], 0.5 * (matrix + matrix.mT), matrix
        )

        local = point_coordinates - positions[:, None, :].to(point_coordinates)
        local_radius = torch.linalg.vector_norm(local, dim=-1)
        point_radial = self._point_radial(local_radius)
        local_left = local.index_select(0, left_atom)
        local_right = local.index_select(0, right_atom)
        radius_left = local_radius.index_select(0, left_atom)
        radius_right = local_radius.index_select(0, right_atom)
        cosine_left = torch.einsum("pij,pj->pi", local_left, axis) / radius_left.clamp_min(
            1.0e-12
        )
        cosine_right = -torch.einsum(
            "pij,pj->pi", local_right, axis
        ) / radius_right.clamp_min(1.0e-12)
        angular_left = _legendre_values(
            self.axial_angular_channels - 1, cosine_left.clamp(-1.0, 1.0)
        )
        angular_right = _legendre_values(
            self.axial_angular_channels - 1, cosine_right.clamp(-1.0, 1.0)
        )
        modes_left = (
            point_radial.index_select(0, left_atom)[..., :, None]
            * angular_left[..., None, :]
        ).flatten(start_dim=-2)
        modes_right = (
            point_radial.index_select(0, right_atom)[..., :, None]
            * angular_right[..., None, :]
        ).flatten(start_dim=-2)
        correction = torch.einsum("pia,pab,pjb->pij", modes_left, matrix, modes_right)
        weight_left = row_weights.index_select(0, left_atom)
        weight_right = row_weights.index_select(0, right_atom)
        return (
            self.coefficient_scale
            * weight_left[:, :, None]
            * correction
            * weight_right[:, None, :]
        )


def monopole_preserving_right_modes(right_modes: torch.Tensor) -> torch.Tensor:
    """Project point modes onto the zero-monopole subspace.

    ``right_modes`` has shape ``[..., points, rank]``.  Subtracting the point
    mean gives ``Y.T @ 1 = 0`` and hence ``(I + X @ Y.T) @ 1 = 1`` for any
    left modes ``X``.
    """

    if right_modes.ndim < 2:
        raise ValueError("right modes must have shape [...,points,rank]")
    return right_modes - right_modes.mean(dim=-2, keepdim=True)


def apply_low_rank_dualization(
    base_blocks: torch.Tensor,
    left_atom: torch.Tensor,
    right_atom: torch.Tensor,
    left_modes: torch.Tensor,
    right_modes: torch.Tensor,
    row_weights: torch.Tensor,
) -> torch.Tensor:
    """Return weighted pair cores after local low-rank dualization.

    Parameters
    ----------
    base_blocks
        Analytic cell kernels with shape ``[pairs,points,points]``.
    left_atom, right_atom
        Atom indices for each block, both shape ``[pairs]``.
    left_modes, right_modes
        Low-rank factors ``X`` and unprojected ``Y`` with shape
        ``[atoms,points,rank]``.
    row_weights
        Overlap/collocation weights with shape ``[atoms,points]``.

    The implementation first left-multiplies by ``I + X_A Y_A.T`` and then
    right-multiplies by ``I + Y_B X_B.T``.  It never materializes either
    ``points x points`` transform.
    """

    if base_blocks.ndim != 3 or base_blocks.shape[-1] != base_blocks.shape[-2]:
        raise ValueError("base blocks must have shape [pairs,points,points]")
    pairs, points, _ = base_blocks.shape
    if left_atom.shape != (pairs,) or right_atom.shape != (pairs,):
        raise ValueError("pair atom indices must have shape [pairs]")
    if left_modes.shape != right_modes.shape or left_modes.ndim != 3:
        raise ValueError("dual modes must share shape [atoms,points,rank]")
    if left_modes.shape[1] != points:
        raise ValueError("dual modes and pair blocks disagree on point count")
    if row_weights.shape != left_modes.shape[:2]:
        raise ValueError("row weights must have shape [atoms,points]")
    tensors = (left_atom, right_atom, left_modes, right_modes, row_weights)
    if any(value.device != base_blocks.device for value in tensors):
        raise ValueError("all dual-core tensors must share a device")
    if any(
        value.dtype != base_blocks.dtype
        for value in (left_modes, right_modes, row_weights)
    ):
        raise ValueError("floating dual-core tensors must share a dtype")

    right_zero = monopole_preserving_right_modes(right_modes)
    x_left = left_modes.index_select(0, left_atom)
    y_left = right_zero.index_select(0, left_atom)
    x_right = left_modes.index_select(0, right_atom)
    y_right = right_zero.index_select(0, right_atom)

    # (I + X_L Y_L.T) G
    left_action = base_blocks + torch.bmm(
        x_left,
        torch.bmm(y_left.mT, base_blocks),
    )
    # left_action (I + Y_R X_R.T)
    core = left_action + torch.bmm(
        torch.bmm(left_action, y_right),
        x_right.mT,
    )
    weight_left = row_weights.index_select(0, left_atom)
    weight_right = row_weights.index_select(0, right_atom)
    return weight_left[:, :, None] * core * weight_right[:, None, :]


def apply_combined_low_rank_dualization(
    base_blocks: torch.Tensor,
    left_atom: torch.Tensor,
    right_atom: torch.Tensor,
    diagonal: torch.Tensor,
    left_modes: torch.Tensor,
    right_modes: torch.Tensor,
) -> torch.Tensor:
    r"""Return ``L_A G_AB L_B.T`` for ``L_A = D_A + X_A Y_A.T``.

    This unrestricted local map is the structural oracle for collapsing the
    historical overlap-row weights and the learned dual transform into one
    solver-free object.  It deliberately imposes neither positivity on the
    diagonal nor a monopole constraint on the right modes: those are useful
    production priors only after the no-PCG capacity question has passed.
    Neither the dense transforms nor a molecular point matrix is materialized.
    """

    if base_blocks.ndim != 3 or base_blocks.shape[-1] != base_blocks.shape[-2]:
        raise ValueError("base blocks must have shape [pairs,points,points]")
    pairs, points, _ = base_blocks.shape
    if left_atom.shape != (pairs,) or right_atom.shape != (pairs,):
        raise ValueError("pair atom indices must have shape [pairs]")
    if left_modes.shape != right_modes.shape or left_modes.ndim != 3:
        raise ValueError("combined dual modes must share shape [atoms,points,rank]")
    if left_modes.shape[1] != points:
        raise ValueError("combined dual modes and pair blocks disagree on point count")
    if diagonal.shape != left_modes.shape[:2]:
        raise ValueError("combined dual diagonal must have shape [atoms,points]")
    tensors = (left_atom, right_atom, diagonal, left_modes, right_modes)
    if any(value.device != base_blocks.device for value in tensors):
        raise ValueError("all combined dual-core tensors must share a device")
    if any(
        value.dtype != base_blocks.dtype
        for value in (diagonal, left_modes, right_modes)
    ):
        raise ValueError("floating combined dual-core tensors must share a dtype")

    d_left = diagonal.index_select(0, left_atom)
    d_right = diagonal.index_select(0, right_atom)
    x_left = left_modes.index_select(0, left_atom)
    y_left = right_modes.index_select(0, left_atom)
    x_right = left_modes.index_select(0, right_atom)
    y_right = right_modes.index_select(0, right_atom)

    left_action = d_left[:, :, None] * base_blocks + torch.bmm(
        x_left,
        torch.bmm(y_left.mT, base_blocks),
    )
    return left_action * d_right[:, None, :] + torch.bmm(
        torch.bmm(left_action, y_right),
        x_right.mT,
    )


class ElementSharedLowRankDualizer(nn.Module):
    """One low-rank dual-cell transform per chemical element.

    This compact controller is useful as a transfer/capacity baseline.  It is
    element-shared and independent of molecular size, but its point-slot
    factors are not by themselves a proof of continuous rotational
    equivariance.  Production promotion therefore requires a separate
    rotation certificate or replacement by SO(3)-coupled radial/angular
    modes.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        points_per_atom: int,
        rank: int,
        *,
        initial_right_scale: float = 1.0e-3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if points_per_atom < 1 or rank < 1:
            raise ValueError("points per atom and rank must be positive")
        if initial_right_scale <= 0.0:
            raise ValueError("initial right-mode scale must be positive")
        generator = torch.Generator().manual_seed(int(seed))
        self.register_buffer("species_atomic_numbers", species)
        self.left_modes = nn.Parameter(
            torch.zeros(species.numel(), points_per_atom, rank)
        )
        self.right_modes = nn.Parameter(
            initial_right_scale
            * torch.randn(
                species.numel(), points_per_atom, rank, generator=generator
            )
        )

    @property
    def points_per_atom(self) -> int:
        return int(self.left_modes.shape[1])

    @property
    def rank(self) -> int:
        return int(self.left_modes.shape[2])

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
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
            raise ValueError(f"dualizer has no parameters for species {missing}")
        return matches.to(torch.long).argmax(dim=1)

    def modes(
        self, atomic_numbers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        species = self.atom_species(atomic_numbers)
        return (
            self.left_modes.index_select(0, species),
            self.right_modes.index_select(0, species),
        )

    def transforms(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """Materialize transforms for diagnostics, never for the hot path."""

        left, right = self.modes(atomic_numbers)
        identity = torch.eye(
            self.points_per_atom,
            dtype=left.dtype,
            device=left.device,
        )
        return identity[None] + left @ monopole_preserving_right_modes(right).mT


class PerAtomLowRankDualizer(nn.Module):
    r"""Unshared atom-local dualizer used only as a structural oracle.

    Each atom owns independent low-rank factors in ``T_A = I + X_A Y_A.T``
    with the right factors projected to exact zero monopole. The model is
    intentionally not transferable: fitting one geometry answers whether an
    atom-local signed congruence can represent the target THC core before a
    geometry generator is designed. It must never be promoted as a
    production controller.
    """

    def __init__(
        self,
        atoms: int,
        points_per_atom: int,
        rank: int,
        *,
        initial_right_scale: float = 1.0e-3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if min(atoms, points_per_atom, rank) < 1:
            raise ValueError("atom, point, and rank counts must be positive")
        if initial_right_scale <= 0.0:
            raise ValueError("initial right-mode scale must be positive")
        generator = torch.Generator().manual_seed(int(seed))
        self.left_modes = nn.Parameter(torch.zeros(atoms, points_per_atom, rank))
        self.right_modes = nn.Parameter(
            initial_right_scale
            * torch.randn(atoms, points_per_atom, rank, generator=generator)
        )

    @property
    def points_per_atom(self) -> int:
        return int(self.left_modes.shape[1])

    @property
    def rank(self) -> int:
        return int(self.left_modes.shape[2])

    def modes(
        self, atomic_numbers: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            atomic_numbers is not None
            and atomic_numbers.numel() != self.left_modes.shape[0]
        ):
            raise ValueError("oracle atom count does not match the supplied molecule")
        return self.left_modes, self.right_modes

    def transforms(self) -> torch.Tensor:
        identity = torch.eye(
            self.points_per_atom,
            dtype=self.left_modes.dtype,
            device=self.left_modes.device,
        )
        return identity[None] + self.left_modes @ monopole_preserving_right_modes(
            self.right_modes
        ).mT


class SO3InvariantRadialAngularDualizer(nn.Module):
    r"""Element-shared local dualizer with a continuous SO(3) contract.

    For each angular degree, point values are expanded in complete real
    spherical multiplets and smooth radial basis functions.  A learned radial
    matrix is shared over every magnetic component,

    ``T_A = I + sum_l U_Al C_Zl U_Al.T``.

    Consequently a rigid rotation mixes only the complete ``m`` multiplets
    and leaves the represented point-space map equivariant.  Parameters are
    shared by element and do not encode atom count, atom order, or molecule-
    specific point slots.  This is the minimal transferable replacement for
    :class:`ElementSharedLowRankDualizer`.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
    ) -> None:
        super().__init__()
        species = torch.as_tensor(species_atomic_numbers, dtype=torch.long)
        if species.ndim != 1 or species.numel() == 0:
            raise ValueError("species atomic numbers must be a nonempty vector")
        if torch.unique(species).numel() != species.numel():
            raise ValueError("species atomic numbers must be unique")
        if radial_channels < 1 or maximum_angular < 0:
            raise ValueError("radial channels must be positive and angular rank nonnegative")
        if radial_scale_bohr <= 0.0:
            raise ValueError("radial scale must be positive")
        self.register_buffer("species_atomic_numbers", species)
        self.radial_channels = int(radial_channels)
        self.maximum_angular = int(maximum_angular)
        self.radial_scale_bohr = float(radial_scale_bohr)
        # Zero initialization is the analytic-cell identity.  Unlike a
        # factorization with two zero factors, this has a nonzero first
        # derivative with respect to every radial coupling.
        self.radial_couplings = nn.Parameter(
            torch.zeros(
                species.numel(),
                self.maximum_angular + 1,
                self.radial_channels,
                self.radial_channels,
            )
        )

    @property
    def rank(self) -> int:
        return self.radial_channels * (self.maximum_angular + 1) ** 2

    def atom_species(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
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
            raise ValueError(f"dualizer has no parameters for species {missing}")
        return matches.to(torch.long).argmax(dim=1)

    def _radial_basis(self, radius: torch.Tensor) -> torch.Tensor:
        # Map the unbounded radius smoothly to [0,1).  This avoids encoding an
        # aspirin-specific outer grid radius while retaining tail resolution.
        coordinate = radius / (radius + self.radial_scale_bohr)
        if self.radial_channels == 1:
            return torch.ones_like(coordinate)[..., None]
        centres = torch.linspace(
            0.0,
            1.0,
            self.radial_channels,
            dtype=radius.dtype,
            device=radius.device,
        )
        spacing = 1.0 / (self.radial_channels - 1)
        radial = torch.exp(
            -0.5 * ((coordinate[..., None] - centres) / spacing) ** 2
        )
        return radial / radial.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(
            1.0e-12
        )

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return low-rank factors for atom-owned point coordinates.

        ``point_coordinates`` has shape ``[atoms,points,3]`` and
        ``atom_positions`` has shape ``[atoms,3]``.  All operations remain in
        the live geometry graph, which is required for conservative forces.
        """

        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        if point_coordinates.device != self.radial_couplings.device:
            raise ValueError("dualizer and point coordinates must share a device")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        coupling = self.radial_couplings.index_select(0, species).to(radial)
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            mixed = torch.einsum(
                "apnm,anr->aprm", modes, coupling[:, angular]
            )
            left.append(mixed.flatten(start_dim=-2))
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class PerAtomSO3RadialAngularDualizer(SO3InvariantRadialAngularDualizer):
    r"""Unshared SO(3) radial/angular dualizer used only as a force oracle.

    This retains the complete-multiplet construction of
    :class:`SO3InvariantRadialAngularDualizer`, but assigns an independent
    radial coupling matrix to every atom.  It therefore answers whether the
    compact equivariant map has enough local capacity before a transferable
    geometry controller is trained.  Atom-indexed parameters make it
    unsuitable for production.
    """

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
    ) -> None:
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        if numbers.ndim != 1 or numbers.numel() == 0:
            raise ValueError("atomic numbers must be a nonempty vector")
        super().__init__(
            torch.unique(numbers).sort().values,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
        )
        self.register_buffer("oracle_atomic_numbers", numbers.clone())
        self.radial_couplings = nn.Parameter(
            torch.zeros(
                numbers.numel(),
                self.maximum_angular + 1,
                self.radial_channels,
                self.radial_channels,
            )
        )

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=self.oracle_atomic_numbers.device,
        )
        if numbers.shape != self.oracle_atomic_numbers.shape or not torch.equal(
            numbers, self.oracle_atomic_numbers
        ):
            raise ValueError("per-atom SO3 oracle molecule or atom order changed")
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        coupling = self.radial_couplings.to(radial)
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            mixed = torch.einsum(
                "apnm,anr->aprm", modes, coupling[:, angular]
            )
            left.append(mixed.flatten(start_dim=-2))
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class EquiformerSO3RadialAngularDualizer(SO3InvariantRadialAngularDualizer):
    r"""SO(3) dualizer conditioned by an existing equivariant geometry trunk.

    The geometry trunk is deliberately *not* registered as a child module.
    It is owned by the molecular-grid controller and can therefore be shared
    with XC/J without duplicating either parameters or checkpoint state.  Its
    invariant ``l=0`` atom features generate additive radial coupling
    matrices, while the point-space map itself retains complete spherical
    multiplets through :class:`SO3InvariantRadialAngularDualizer`.

    The output head is zero initialized, so upgrading a static SO(3)
    checkpoint is exactly function preserving.  Although the conditioning is
    geometry dependent, it only changes the density-quadratic dual map; this
    class does not add a geometry-only energy correction.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
        environment_input_channels: int = 64,
        environment_hidden_channels: int = 64,
        environment_layers: int = 2,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(
            species_atomic_numbers,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
        )
        if min(
            environment_input_channels,
            environment_hidden_channels,
            environment_layers,
        ) < 1:
            raise ValueError("Equiformer environment dimensions must be positive")
        self.environment_input_channels = int(environment_input_channels)
        self.environment_hidden_channels = int(environment_hidden_channels)
        self.environment_layers = int(environment_layers)
        layers: list[nn.Module] = [
            nn.LayerNorm(self.environment_input_channels),
            nn.Linear(
                self.environment_input_channels, self.environment_hidden_channels
            ),
            nn.SiLU(),
        ]
        for _ in range(self.environment_layers - 1):
            layers.extend(
                (
                    nn.Linear(
                        self.environment_hidden_channels,
                        self.environment_hidden_channels,
                    ),
                    nn.SiLU(),
                )
            )
        output = nn.Linear(
            self.environment_hidden_channels,
            (self.maximum_angular + 1)
            * self.radial_channels
            * self.radial_channels,
        )
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.environment_network = nn.Sequential(*layers)
        object.__setattr__(self, "_environment_backbone", None)
        if backbone is not None:
            self.set_backbone(backbone)

    def set_backbone(self, backbone: nn.Module) -> None:
        """Attach the grid-owned geometry trunk without registering a copy."""

        if not hasattr(backbone, "hub_features_batch"):
            raise TypeError("Equiformer backbone must expose hub_features_batch")
        widths = getattr(backbone, "feature_widths", None)
        if widths is not None and int(widths[0]) != self.environment_input_channels:
            raise ValueError(
                "Equiformer l=0 width differs from the configured input width: "
                f"{int(widths[0])} != {self.environment_input_channels}"
            )
        object.__setattr__(self, "_environment_backbone", backbone)

    def _environment_features(
        self, atomic_numbers: torch.Tensor, atom_positions: torch.Tensor
    ) -> torch.Tensor:
        backbone = self._environment_backbone
        if backbone is None:
            raise RuntimeError("Equiformer geometry backbone has not been attached")
        features = backbone.hub_features_batch(
            atom_positions[None], atomic_numbers
        )
        if not features:
            raise RuntimeError("Equiformer backbone returned no angular features")
        scalar = features[0]
        if scalar.ndim != 4 or scalar.shape[:2] != (1, len(atom_positions)):
            raise RuntimeError(
                "unexpected Equiformer scalar feature shape " f"{tuple(scalar.shape)}"
            )
        if scalar.shape[-1] != 1:
            raise RuntimeError("Equiformer l=0 multiplet must have one component")
        scalar = scalar[0, :, :, 0]
        if scalar.shape[-1] != self.environment_input_channels:
            raise RuntimeError(
                "Equiformer scalar width changed: "
                f"{scalar.shape[-1]} != {self.environment_input_channels}"
            )
        return scalar

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        base = self.radial_couplings.index_select(0, species).to(radial)
        features = self._environment_features(
            atomic_numbers, atom_positions.to(point_coordinates)
        )
        update = self.environment_network(
            features.to(self.environment_network[0].weight.dtype)
        ).to(radial)
        coupling = base + update.reshape(
            len(atom_positions),
            self.maximum_angular + 1,
            self.radial_channels,
            self.radial_channels,
        )
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            mixed = torch.einsum(
                "apnm,anr->aprm", modes, coupling[:, angular]
            )
            left.append(mixed.flatten(start_dim=-2))
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class EquivariantEquiformerSO3RadialAngularDualizer(
    SO3InvariantRadialAngularDualizer
):
    r"""Environment-anisotropic, solver-free atom-local dualizer.

    The scalar Equiformer dualizer above can change radial couplings but keeps
    every atomic map isotropic.  This variant consumes the complete geometry
    multiplets and tensor-products them with the point modes,

    .. math::

       X_A = X_A^{(0)} + \mathcal T_Z(U_A,h_A),\qquad Y_A=U_A.

    It can therefore rotate and mix the useful dual directions as the local
    molecular environment changes.  The output remains a complete SO(3)
    representation, so ``D + X Y.T`` is covariant rather than tied to a
    laboratory frame.  Tensor-product weights are zero initialized, making
    an upgrade from the static SO3 checkpoint exactly function preserving.

    As for :class:`EquiformerSO3RadialAngularDualizer`, the backbone is owned
    by the existing grid controller and attached without registering a second
    checkpoint copy.  Geometry only parameterizes the electronic quadratic
    map; no geometry-only scalar energy is introduced.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
        environment_input_channels: int = 64,
        environment_channels: int = 4,
        condition_right_modes: bool = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(
            species_atomic_numbers,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
        )
        if min(environment_input_channels, environment_channels) < 1:
            raise ValueError("equivariant environment dimensions must be positive")
        self.environment_input_channels = int(environment_input_channels)
        self.environment_channels = int(environment_channels)
        self.condition_right_modes = bool(condition_right_modes)
        parity = lambda degree: 1 if degree % 2 == 0 else -1  # noqa: E731
        self.point_irreps = o3.Irreps(
            [
                (self.radial_channels, (degree, parity(degree)))
                for degree in range(self.maximum_angular + 1)
            ]
        )
        self.environment_input_irreps = o3.Irreps(
            [
                (self.environment_input_channels, (degree, parity(degree)))
                for degree in range(self.maximum_angular + 1)
            ]
        )
        self.environment_irreps = o3.Irreps(
            [
                (self.environment_channels, (degree, parity(degree)))
                for degree in range(self.maximum_angular + 1)
            ]
        )
        self.environment_projection = o3.Linear(
            self.environment_input_irreps, self.environment_irreps
        )
        self.environment_tensor_products = nn.ModuleList(
            o3.FullyConnectedTensorProduct(
                self.point_irreps,
                self.environment_irreps,
                self.point_irreps,
                internal_weights=True,
                shared_weights=True,
            )
            for _ in range(int(self.species_atomic_numbers.numel()))
        )
        for product in self.environment_tensor_products:
            nn.init.zeros_(product.weight)
        self.environment_right_tensor_products = nn.ModuleList()
        if self.condition_right_modes:
            self.environment_right_tensor_products.extend(
                o3.FullyConnectedTensorProduct(
                    self.point_irreps,
                    self.environment_irreps,
                    self.point_irreps,
                    internal_weights=True,
                    shared_weights=True,
                )
                for _ in range(int(self.species_atomic_numbers.numel()))
            )
            for product in self.environment_right_tensor_products:
                nn.init.zeros_(product.weight)
        object.__setattr__(self, "_environment_backbone", None)
        if backbone is not None:
            self.set_backbone(backbone)

    def set_backbone(self, backbone: nn.Module) -> None:
        """Attach the shared geometry backbone without registering a copy."""

        if not hasattr(backbone, "hub_features_batch"):
            raise TypeError("Equiformer backbone must expose hub_features_batch")
        widths = getattr(backbone, "feature_widths", None)
        if widths is not None:
            if len(widths) <= self.maximum_angular:
                raise ValueError("Equiformer backbone does not cover the dualizer lmax")
            selected = tuple(int(value) for value in widths[: self.maximum_angular + 1])
            if any(value != self.environment_input_channels for value in selected):
                raise ValueError(
                    "Equiformer feature widths differ from the configured input width: "
                    f"{selected}"
                )
        object.__setattr__(self, "_environment_backbone", backbone)

    def _environment_features(
        self, atomic_numbers: torch.Tensor, atom_positions: torch.Tensor
    ) -> torch.Tensor:
        backbone = self._environment_backbone
        if backbone is None:
            raise RuntimeError("Equiformer geometry backbone has not been attached")
        features = backbone.hub_features_batch(atom_positions[None], atomic_numbers)
        if len(features) <= self.maximum_angular:
            raise RuntimeError("Equiformer features do not cover the dualizer lmax")
        rows = []
        atoms = len(atom_positions)
        for degree in range(self.maximum_angular + 1):
            value = features[degree]
            expected = (1, atoms, self.environment_input_channels, 2 * degree + 1)
            if tuple(value.shape) != expected:
                raise RuntimeError(
                    f"unexpected degree-{degree} Equiformer shape "
                    f"{tuple(value.shape)} != {expected}"
                )
            rows.append(value[0].flatten(1))
        return torch.cat(rows, dim=-1)

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        coupling = self.radial_couplings.index_select(0, species).to(radial)
        point_rows = []
        mixed_rows = []
        for degree in range(self.maximum_angular + 1):
            harmonic = o3.spherical_harmonics(
                degree,
                displacement,
                normalize=True,
                normalization="integral",
            ).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            point_rows.append(modes.flatten(start_dim=-2))
            mixed_rows.append(
                torch.einsum("apnm,anr->aprm", modes, coupling[:, degree]).flatten(
                    start_dim=-2
                )
            )
        point_modes = torch.cat(point_rows, dim=-1)
        mixed = torch.cat(mixed_rows, dim=-1)
        environment = self.environment_projection(
            self._environment_features(
                atomic_numbers, atom_positions.to(point_coordinates)
            ).to(point_modes)
        )
        modulation = torch.zeros_like(point_modes)
        right_modulation = torch.zeros_like(point_modes)
        points = point_modes.shape[1]
        for species_index, product in enumerate(self.environment_tensor_products):
            selected = torch.nonzero(
                species == species_index, as_tuple=False
            ).flatten()
            if not selected.numel():
                continue
            local_modes = point_modes.index_select(0, selected)
            local_environment = environment.index_select(0, selected)
            expanded = local_environment[:, None, :].expand(-1, points, -1)
            value = product(
                local_modes.reshape(-1, self.point_irreps.dim),
                expanded.reshape(-1, self.environment_irreps.dim),
            ).reshape(selected.numel(), points, self.point_irreps.dim)
            modulation = modulation.index_copy(0, selected, value)
            if self.condition_right_modes:
                right_value = self.environment_right_tensor_products[species_index](
                    local_modes.reshape(-1, self.point_irreps.dim),
                    expanded.reshape(-1, self.environment_irreps.dim),
                ).reshape(selected.numel(), points, self.point_irreps.dim)
                right_modulation = right_modulation.index_copy(
                    0, selected, right_value
                )
        return mixed + modulation, point_modes + right_modulation


class MessagePassingSO3RadialAngularDualizer(SO3InvariantRadialAngularDualizer):
    r"""Fixed-depth local learned inverse for solver-free dualization.

    Scalar atom states undergo a bounded number of smooth radial neighbor
    updates before producing the SO(3)-invariant radial coupling matrices.
    This is the operational analogue of replacing a few PCG refinements by a
    fixed number of learned local updates: inference contains no convergence
    loop or global solve, and neighbor-list execution is linear at bounded
    density.  The zero-initialized output preserves a supplied static
    dualizer exactly at construction.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
        environment_hidden_channels: int = 64,
        environment_radial_channels: int = 12,
        environment_layers: int = 4,
        environment_cutoff_bohr: float = 15.117808996,
    ) -> None:
        super().__init__(
            species_atomic_numbers,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
        )
        if min(
            environment_hidden_channels,
            environment_radial_channels,
            environment_layers,
        ) < 1 or environment_cutoff_bohr <= 0.0:
            raise ValueError("message-passing environment dimensions must be positive")
        self.environment_hidden_channels = int(environment_hidden_channels)
        self.environment_radial_channels = int(environment_radial_channels)
        self.environment_layers = int(environment_layers)
        self.environment_cutoff_bohr = float(environment_cutoff_bohr)
        self.environment_species_embedding = nn.Embedding(
            len(self.species_atomic_numbers), self.environment_hidden_channels
        )
        self.register_buffer(
            "environment_radial_centres",
            torch.linspace(
                0.0,
                self.environment_cutoff_bohr,
                self.environment_radial_channels,
            ),
        )
        self.environment_filters = nn.ModuleList()
        self.environment_neighbor_maps = nn.ModuleList()
        self.environment_updates = nn.ModuleList()
        for _ in range(self.environment_layers):
            self.environment_filters.append(
                nn.Sequential(
                    nn.Linear(
                        self.environment_radial_channels,
                        self.environment_hidden_channels,
                    ),
                    nn.SiLU(),
                    nn.Linear(
                        self.environment_hidden_channels,
                        self.environment_hidden_channels,
                    ),
                )
            )
            self.environment_neighbor_maps.append(
                nn.Linear(
                    self.environment_hidden_channels,
                    self.environment_hidden_channels,
                    bias=False,
                )
            )
            self.environment_updates.append(
                nn.Sequential(
                    nn.Linear(
                        2 * self.environment_hidden_channels,
                        self.environment_hidden_channels,
                    ),
                    nn.SiLU(),
                    nn.Linear(
                        self.environment_hidden_channels,
                        self.environment_hidden_channels,
                    ),
                )
            )
        self.environment_output = nn.Linear(
            self.environment_hidden_channels,
            (self.maximum_angular + 1)
            * self.radial_channels
            * self.radial_channels,
        )
        nn.init.zeros_(self.environment_output.weight)
        nn.init.zeros_(self.environment_output.bias)

    def _environment_state(
        self, atomic_numbers: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        atoms = len(positions)
        species = self.atom_species(atomic_numbers)
        state = self.environment_species_embedding(species).to(positions)
        displacement = positions[:, None, :] - positions[None, :, :]
        squared = displacement.square().sum(dim=-1)
        diagonal = torch.eye(atoms, dtype=torch.bool, device=positions.device)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        active = (distance < self.environment_cutoff_bohr) & ~diagonal
        coordinate = (distance / self.environment_cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            active,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        spacing = self.environment_cutoff_bohr / max(
            self.environment_radial_channels - 1, 1
        )
        radial = torch.exp(
            -0.5
            * (
                (distance[..., None] - self.environment_radial_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        ) * envelope[..., None]
        for radial_filter, neighbor_map, update in zip(
            self.environment_filters,
            self.environment_neighbor_maps,
            self.environment_updates,
            strict=True,
        ):
            filtering = radial_filter(radial)
            neighbor = neighbor_map(state)
            message = (filtering * neighbor[None, :, :]).sum(dim=1)
            state = state + update(torch.cat((state, message), dim=-1))
        return state

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        base = self.radial_couplings.index_select(0, species).to(radial)
        state = self._environment_state(
            atomic_numbers, atom_positions.to(point_coordinates)
        )
        update = self.environment_output(state).reshape(
            len(atom_positions),
            self.maximum_angular + 1,
            self.radial_channels,
            self.radial_channels,
        )
        coupling = base + update.to(radial)
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            mixed = torch.einsum(
                "apnm,anr->aprm", modes, coupling[:, angular]
            )
            left.append(mixed.flatten(start_dim=-2))
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class EnvironmentSO3RadialAngularDualizer(SO3InvariantRadialAngularDualizer):
    r"""Locally environment-conditioned SO(3) dual-cell transform.

    The parent radial/angular modes are unchanged.  A small invariant atom
    environment made from element-resolved radial sums predicts an additive
    radial coupling matrix for each angular degree.  The same coupling is
    shared across all magnetic components, so complete multiplets and the
    continuous SO(3) contract are preserved.  The output is used only inside
    a density-quadratic energy; there is no geometry-only correction.

    The dense distance construction is convenient for small molecules.  The
    representation has a strict radial cutoff and its sums can be evaluated
    from an ordinary neighbor list in ``O(N)`` work at bounded density.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
        environment_radial_channels: int = 8,
        environment_hidden_channels: int = 32,
        environment_layers: int = 2,
        environment_cutoff_bohr: float = 15.117808996,
        environment_maximum_angular: int = 0,
    ) -> None:
        super().__init__(
            species_atomic_numbers,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
        )
        if min(environment_radial_channels, environment_hidden_channels) < 1:
            raise ValueError("environment channel counts must be positive")
        if (
            environment_layers < 1
            or environment_cutoff_bohr <= 0.0
            or environment_maximum_angular < 0
        ):
            raise ValueError("environment layers/cutoff must be positive")
        self.environment_radial_channels = int(environment_radial_channels)
        self.environment_hidden_channels = int(environment_hidden_channels)
        self.environment_layers = int(environment_layers)
        self.environment_cutoff_bohr = float(environment_cutoff_bohr)
        self.environment_maximum_angular = int(environment_maximum_angular)
        self.register_buffer(
            "environment_centres",
            torch.linspace(
                0.0, self.environment_cutoff_bohr, self.environment_radial_channels
            ),
        )
        input_channels = len(self.species_atomic_numbers) * (
            1
            + self.environment_radial_channels
            * (1 + self.environment_maximum_angular)
        )
        output_channels = (
            (self.maximum_angular + 1)
            * self.radial_channels
            * self.radial_channels
        )
        layers: list[nn.Module] = [
            nn.Linear(input_channels, self.environment_hidden_channels),
            nn.SiLU(),
        ]
        for _ in range(self.environment_layers - 1):
            layers.extend(
                (
                    nn.Linear(
                        self.environment_hidden_channels,
                        self.environment_hidden_channels,
                    ),
                    nn.SiLU(),
                )
            )
        output = nn.Linear(self.environment_hidden_channels, output_channels)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.environment_network = nn.Sequential(*layers)

    def _environment(self, atomic_numbers: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        atoms = positions.shape[0]
        displacement = positions[:, None, :] - positions[None, :, :]
        squared = displacement.square().sum(dim=-1)
        diagonal = torch.eye(atoms, dtype=torch.bool, device=positions.device)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        spacing = self.environment_cutoff_bohr / max(
            self.environment_radial_channels - 1, 1
        )
        radial = torch.exp(
            -0.5
            * (
                (distance[..., None] - self.environment_centres.to(distance))
                / max(spacing, 1.0e-6)
            ).square()
        )
        coordinate = (distance / self.environment_cutoff_bohr).clamp(0.0, 1.0)
        cutoff = torch.where(
            (distance < self.environment_cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        radial = radial * cutoff[..., None]
        species = self.atom_species(atomic_numbers)
        one_hot = torch.nn.functional.one_hot(
            species, num_classes=len(self.species_atomic_numbers)
        ).to(radial)
        features = [torch.einsum("ijr,js->isr", radial, one_hot).flatten(-2)]
        # Rotationally invariant angular power features retain three-body
        # geometry that an element-resolved radial histogram discards.  They
        # are local, smooth and require no frame alignment.
        for angular in range(1, self.environment_maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            moment = torch.einsum(
                "ijr,ijm,js->isrm", radial, harmonic, one_hot
            )
            power = moment.square().sum(dim=-1)
            features.append(power.flatten(-2))
        environment = torch.cat(features, dim=-1)
        self_species = one_hot
        return torch.cat((self_species, environment), dim=-1)

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        if atom_positions.shape != (point_coordinates.shape[0], 3):
            raise ValueError("atom positions and point ownership disagree")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        base = self.radial_couplings.index_select(0, species).to(radial)
        environment = self._environment(
            atomic_numbers, atom_positions.to(point_coordinates)
        )
        update = self.environment_network(
            environment.to(self.environment_network[0].weight.dtype)
        ).to(radial)
        update = update.reshape(
            len(atom_positions),
            self.maximum_angular + 1,
            self.radial_channels,
            self.radial_channels,
        )
        coupling = base + update
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            mixed = torch.einsum(
                "apnm,anr->aprm", modes, coupling[:, angular]
            )
            left.append(mixed.flatten(start_dim=-2))
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class NeighborFieldSO3RadialAngularDualizer(EnvironmentSO3RadialAngularDualizer):
    r"""Environment dualizer with an anisotropic scalar field on grid points.

    The parent environment controller changes one radial matrix per atom and
    angular degree, which leaves each atom-local map spherically symmetric.
    This extension evaluates element-resolved neighbor fields at every owned
    point.  Point--neighbor distances are rotational invariants but vary with
    the point's orientation relative to each bond, allowing the atom-local
    dual map to respond anisotropically to its molecular environment.

    All coefficients remain element shared.  The field has an exact pair
    cutoff and can be accumulated from a conventional bounded neighbor list,
    giving ``O(N * points_per_atom * neighbors)`` preparation.
    """

    def __init__(
        self,
        species_atomic_numbers: torch.Tensor,
        radial_channels: int,
        maximum_angular: int,
        *,
        radial_scale_bohr: float = 4.0,
        environment_radial_channels: int = 8,
        environment_hidden_channels: int = 32,
        environment_layers: int = 2,
        environment_cutoff_bohr: float = 15.117808996,
        environment_maximum_angular: int = 0,
        neighbor_field_channels: int = 4,
        neighbor_field_cutoff_bohr: float = 7.558904498,
        neighbor_field_scale: float = 1.0,
    ) -> None:
        super().__init__(
            species_atomic_numbers,
            radial_channels,
            maximum_angular,
            radial_scale_bohr=radial_scale_bohr,
            environment_radial_channels=environment_radial_channels,
            environment_hidden_channels=environment_hidden_channels,
            environment_layers=environment_layers,
            environment_cutoff_bohr=environment_cutoff_bohr,
            environment_maximum_angular=environment_maximum_angular,
        )
        if neighbor_field_channels < 1:
            raise ValueError("neighbor field channels must be positive")
        if min(neighbor_field_cutoff_bohr, neighbor_field_scale) <= 0.0:
            raise ValueError("neighbor field cutoff and scale must be positive")
        self.neighbor_field_channels = int(neighbor_field_channels)
        self.neighbor_field_cutoff_bohr = float(neighbor_field_cutoff_bohr)
        self.neighbor_field_scale = float(neighbor_field_scale)
        self.register_buffer(
            "neighbor_field_centres",
            torch.linspace(
                0.0, self.neighbor_field_cutoff_bohr, self.neighbor_field_channels
            ),
        )
        self.neighbor_field_couplings = nn.Parameter(
            torch.zeros(
                len(self.species_atomic_numbers),
                self.maximum_angular + 1,
                len(self.species_atomic_numbers),
                self.neighbor_field_channels,
                self.radial_channels,
                self.radial_channels,
            )
        )

    def _point_neighbor_field(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> torch.Tensor:
        atoms = atom_positions.shape[0]
        owner_to_neighbor = atom_positions[:, None, :] - atom_positions[None, :, :]
        pair_squared = owner_to_neighbor.square().sum(dim=-1)
        diagonal = torch.eye(atoms, dtype=torch.bool, device=atom_positions.device)
        pair_distance = torch.where(
            diagonal,
            torch.zeros_like(pair_squared),
            (pair_squared + diagonal.to(pair_squared)).sqrt(),
        )
        coordinate = (pair_distance / self.neighbor_field_cutoff_bohr).clamp(0.0, 1.0)
        envelope = torch.where(
            (pair_distance < self.neighbor_field_cutoff_bohr) & ~diagonal,
            (1.0 - coordinate.square()).square(),
            torch.zeros_like(coordinate),
        )
        point_to_neighbor = point_coordinates[:, :, None, :] - atom_positions[
            None, None, :, :
        ].to(point_coordinates)
        point_distance = torch.linalg.vector_norm(point_to_neighbor, dim=-1)
        spacing = self.neighbor_field_cutoff_bohr / max(
            self.neighbor_field_channels - 1, 1
        )
        radial = torch.exp(
            -0.5
            * (
                (
                    point_distance[..., None]
                    - self.neighbor_field_centres.to(point_distance)
                )
                / max(spacing, 1.0e-6)
            ).square()
        )
        neighbor_species = self.atom_species(atomic_numbers)
        one_hot = torch.nn.functional.one_hot(
            neighbor_species, num_classes=len(self.species_atomic_numbers)
        ).to(radial)
        return torch.einsum(
            "apbk,ab,bs->apsk", radial, envelope.to(radial), one_hot
        )

    def modes(
        self,
        atomic_numbers: torch.Tensor,
        point_coordinates: torch.Tensor,
        atom_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError("point coordinates must have shape [atoms,points,3]")
        displacement = point_coordinates - atom_positions[:, None, :].to(
            point_coordinates
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = self._radial_basis(radius)
        species = self.atom_species(atomic_numbers)
        base = self.radial_couplings.index_select(0, species).to(radial)
        environment = self._environment(
            atomic_numbers, atom_positions.to(point_coordinates)
        )
        invariant_update = self.environment_network(
            environment.to(self.environment_network[0].weight.dtype)
        ).to(radial)
        invariant_update = invariant_update.reshape(
            len(atom_positions),
            self.maximum_angular + 1,
            self.radial_channels,
            self.radial_channels,
        )
        point_field = self._point_neighbor_field(
            atomic_numbers, point_coordinates, atom_positions.to(point_coordinates)
        )
        field_coupling = self.neighbor_field_couplings.index_select(0, species).to(
            radial
        )
        left = []
        right = []
        for angular in range(self.maximum_angular + 1):
            harmonic = real_spherical_harmonics(angular, displacement).to(radial)
            modes = radial[..., :, None] * harmonic[..., None, :]
            isotropic = torch.einsum(
                "apnm,anr->aprm", modes, base[:, angular] + invariant_update[:, angular]
            )
            anisotropic = torch.einsum(
                "apsk,apnm,asknr->aprm",
                point_field,
                modes,
                field_coupling[:, angular],
            )
            left.append(
                (isotropic + self.neighbor_field_scale * anisotropic).flatten(
                    start_dim=-2
                )
            )
            right.append(modes.flatten(start_dim=-2))
        return torch.cat(left, dim=-1), torch.cat(right, dim=-1)


class _THCInferenceEnergyOperator(torch.autograd.Function):
    """First-derivative-specialized THC scalar and value-only Fock matrix.

    Training retains the ordinary tensor implementation below because an
    operator loss needs derivatives of the returned Fock matrix.  Production
    force evaluation instead needs only the first nuclear derivative of the
    scalar; recording every pair contraction in a generic reverse graph is
    unnecessarily expensive.  This boundary returns exact cotangents for the
    density, chart, and live coupling blocks while marking the already exact
    Fock value non-differentiable.
    """

    @staticmethod
    def forward(
        ctx,
        densities: torch.Tensor,
        chart_by_atom: torch.Tensor,
        coupling_blocks: torch.Tensor,
        left_atom: torch.Tensor,
        right_atom: torch.Tensor,
        block_chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        symmetric_density = 0.5 * (densities + densities.mT)
        density_shape = symmetric_density.shape
        orbitals = int(density_shape[-1])
        flat_density = symmetric_density.reshape(-1, orbitals, orbitals)
        result = flat_density.new_zeros(flat_density.shape[0])
        fock = torch.zeros_like(flat_density)
        gamma_chunks = []
        blocks = int(left_atom.numel())
        chunk_size = min(int(block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = left_atom[start:stop]
            right_indices = right_atom[start:stop]
            c_left = chart_by_atom.index_select(0, left_indices)
            c_right = chart_by_atom.index_select(0, right_indices)
            left_density = torch.einsum("bpi,kij->kbpj", c_left, flat_density)
            gamma = torch.einsum("kbpi,bqi->kbpq", left_density, c_right)
            gamma_chunks.append(gamma)
            action = gamma * coupling_blocks[start:stop]
            diagonal = left_indices == right_indices
            weight = torch.where(
                diagonal,
                gamma.new_tensor(0.5),
                gamma.new_tensor(1.0),
            )
            result = result - torch.sum(
                torch.sum(gamma * action, dim=(-2, -1)) * weight,
                dim=-1,
            )
            right_action = torch.einsum("kbpq,bqj->kbpj", action, c_right)
            cross = torch.einsum("bpi,kbpj->kij", c_left, right_action)
            off_right = right_action * (~diagonal).to(action)[None, :, None, None]
            off_cross = torch.einsum("bpi,kbpj->kij", c_left, off_right)
            fock = fock - cross - off_cross.mT
        fock = 0.5 * (fock + fock.mT)
        gamma_all = torch.cat(gamma_chunks, dim=1)
        ctx.save_for_backward(
            symmetric_density,
            chart_by_atom,
            coupling_blocks,
            left_atom,
            right_atom,
            gamma_all,
        )
        ctx.block_chunk_size = chunk_size
        ctx.mark_non_differentiable(fock)
        return result.reshape(density_shape[:-2]), fock.reshape(density_shape)

    @staticmethod
    def backward(ctx, grad_energy, _grad_fock):
        (
            densities,
            chart_by_atom,
            coupling_blocks,
            left_atom,
            right_atom,
            gamma_all,
        ) = ctx.saved_tensors
        density_shape = densities.shape
        orbitals = int(density_shape[-1])
        flat_density = densities.reshape(-1, orbitals, orbitals)
        flat_scale = grad_energy.reshape(-1)
        grad_density = torch.zeros_like(flat_density)
        grad_chart = torch.zeros_like(chart_by_atom)
        grad_coupling = torch.zeros_like(coupling_blocks)
        blocks = int(left_atom.numel())
        chunk_size = int(ctx.block_chunk_size)
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = left_atom[start:stop]
            right_indices = right_atom[start:stop]
            c_left = chart_by_atom.index_select(0, left_indices)
            c_right = chart_by_atom.index_select(0, right_indices)
            gamma = gamma_all[:, start:stop]
            coupling = coupling_blocks[start:stop]
            diagonal = left_indices == right_indices
            weight = torch.where(
                diagonal,
                gamma.new_tensor(0.5),
                gamma.new_tensor(1.0),
            )
            scaled_weight = flat_scale[:, None] * weight[None]
            grad_gamma = (
                -2.0
                * scaled_weight[:, :, None, None]
                * gamma
                * coupling[None]
            )
            grad_coupling[start:stop] = -torch.sum(
                scaled_weight[:, :, None, None] * gamma.square(), dim=0
            )

            local_density = torch.einsum(
                "bpi,kbpq,bqj->kij", c_left, grad_gamma, c_right
            )
            grad_density = grad_density + 0.5 * (
                local_density + local_density.mT
            )
            grad_left = torch.einsum(
                "kbpq,bqj,kij->bpi", grad_gamma, c_right, flat_density
            )
            grad_right = torch.einsum(
                "kbpq,bpi,kij->bqj", grad_gamma, c_left, flat_density
            )
            grad_chart.index_add_(0, left_indices, grad_left)
            grad_chart.index_add_(0, right_indices, grad_right)
        return (
            grad_density.reshape(density_shape),
            grad_chart,
            grad_coupling,
            None,
            None,
            None,
        )


@dataclass(frozen=True)
class AtomLocalDualTHCContext:
    """Fixed-geometry exact-quadratic THC context in atom-pair blocks."""

    # The hand-derived first-derivative boundary reduces the validation-frame
    # allocation by about 0.42 GiB, but its measured 5090 wall time is no
    # better than the optimized generic reverse (159.2 versus 155.7 ms for the
    # complete assembled boundary).  Keep it as an explicit low-memory option
    # rather than silently making it the speed default.
    prefer_inference_energy_operator = False

    chart_by_atom: torch.Tensor
    coupling_blocks: torch.Tensor
    left_atom: torch.Tensor
    right_atom: torch.Tensor
    # Keep the temporary ``pair x point x AO`` work bounded while avoiding a
    # Python launch (and, on CUDA, two device-to-host scalar synchronizations)
    # for every atom pair.  This is an execution parameter only: changing it
    # changes summation order, never the represented quadratic functional.
    block_chunk_size: int = 64
    # Debug/qualification lane for scalar finite differences.  The physical
    # contractions remain in their native dtype; only the cancellation-prone
    # block reduction is accumulated in FP64.
    high_precision_energy_reduction: bool = False
    # Discrete topology is fixed for this context. Preparing these integer
    # gathers once avoids both a GPU scalar read and a dynamic boolean gather
    # on every oriented response action (and permits CUDA graph replay).
    _off_diagonal_rows: tuple[torch.Tensor, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        blocks = int(self.left_atom.numel())
        if self.right_atom.shape != self.left_atom.shape:
            raise ValueError("left/right THC atom-pair indices disagree")
        if self.coupling_blocks.ndim != 3 or self.coupling_blocks.shape[0] != blocks:
            raise ValueError("one THC coupling block is required per atom pair")
        points = int(self.chart_by_atom.shape[-2])
        if self.coupling_blocks.shape[-2:] != (points, points):
            raise ValueError("THC chart and coupling point dimensions disagree")
        if int(self.block_chunk_size) < 1:
            raise ValueError("THC block chunk size must be positive")
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        off = self.left_atom.detach().cpu() != self.right_atom.detach().cpu()
        object.__setattr__(self, "_off_diagonal_rows", tuple(
            torch.nonzero(off[start:start+chunk_size], as_tuple=False).flatten().to(self.left_atom.device)
            for start in range(0, blocks, chunk_size)
        ))

    def _validate_density(self, density: torch.Tensor) -> None:
        if density.ndim < 2 or density.shape[-1] != density.shape[-2]:
            raise ValueError("density matrices must be square")
        if density.shape[-1] != self.chart_by_atom.shape[-1]:
            raise ValueError("density and THC chart disagree")

    def _single_operator_energy(
        self, density: torch.Tensor, *, operator: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._validate_density(density)
        # This context represents the physical Hermitian density channel.  The
        # explicit symmetrization also makes the autograd derivative of the
        # scalar agree with the returned symmetric Fock contribution when a
        # caller supplies an unconstrained leaf tensor.
        density = 0.5 * (density + density.mT)
        result = torch.zeros(
            density.shape[:-2],
            dtype=(torch.float64 if self.high_precision_energy_reduction else density.dtype),
            device=density.device,
        )
        fock = torch.zeros_like(density) if operator else None
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = self.left_atom[start:stop]
            right_indices = self.right_atom[start:stop]
            c_left = self.chart_by_atom.index_select(0, left_indices)
            c_right = self.chart_by_atom.index_select(0, right_indices)

            # ``left_density`` is the only pair x point x AO temporary.  The
            # two-stage form gives the contraction planner an unambiguous
            # bounded path and supports arbitrary leading density batches.
            left_density = torch.einsum("bpi,...ij->...bpj", c_left, density)
            gamma = torch.einsum("...bpi,bqi->...bpq", left_density, c_right)
            action = gamma * self.coupling_blocks[start:stop]

            diagonal = left_indices == right_indices
            # Device arithmetic avoids CPU scalar-tensor copies during SCF
            # CUDA capture, preserving 1/2 self and unit unordered-pair weights.
            energy_weight = 1.0 - 0.5 * diagonal.to(gamma.dtype)
            energy_integrand = gamma * action
            if self.high_precision_energy_reduction:
                energy_integrand = energy_integrand.to(torch.float64)
                energy_weight = energy_weight.to(torch.float64)
            block_energy = torch.sum(energy_integrand, dim=(-2, -1))
            result = result - torch.sum(block_energy * energy_weight, dim=-1)

            if fock is not None:
                # Every unordered block contributes ``-C_l^T A C_r``.  An
                # off-diagonal atom pair additionally contributes its
                # transpose; diagonal pairs do not.  Summing the block axis
                # inside the contraction avoids a ``pair x AO x AO`` tensor.
                right_action = torch.einsum("...bpq,bqj->...bpj", action, c_right)
                cross = torch.einsum("bpi,...bpj->...ij", c_left, right_action)
                off_diagonal = (~diagonal).to(action)
                off_right_action = right_action * off_diagonal.reshape(
                    *((1,) * (right_action.ndim - 3)), -1, 1, 1
                )
                off_cross = torch.einsum(
                    "bpi,...bpj->...ij", c_left, off_right_action
                )
                fock = fock - cross - off_cross.mT
        if fock is not None:
            fock = 0.5 * (fock + fock.mT)
        return result, fock

    def energy(self, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Return the spin-separable exchange energy from one scalar."""

        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta THC densities disagree")
        densities = torch.stack((alpha, beta), dim=-3)
        per_spin, _ = self._single_operator_energy(densities, operator=False)
        return per_spin.sum(dim=-1)

    def energy_operator(
        self, alpha: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return energy and both variational operators in one traversal.

        This is mathematically identical to calling :meth:`energy` and
        :meth:`operator` separately, but it avoids repeating every atom-pair
        contraction.  Keeping the shared traversal differentiable is useful
        for force-aware training, where the nuclear derivative of the scalar
        and electronic derivative losses must be optimized together.
        """

        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta THC densities disagree")
        densities = torch.stack((alpha, beta), dim=-3)
        per_spin, operators = self._single_operator_energy(densities, operator=True)
        assert operators is not None
        return (
            per_spin.sum(dim=-1),
            operators.select(-3, 0),
            operators.select(-3, 1),
        )

    def inference_energy_operator(
        self, alpha: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the exact scalar/Fock values with a compact force backward.

        The Fock outputs are intentionally value-only.  Use
        :meth:`energy_operator` when differentiating an operator loss during
        training; production SCF/MD obtains electronic response from the
        explicit quadratic :meth:`response_action` instead.
        """

        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta THC densities disagree")
        densities = torch.stack((alpha, beta), dim=-3)
        per_spin, operators = _THCInferenceEnergyOperator.apply(
            densities,
            self.chart_by_atom,
            self.coupling_blocks,
            self.left_atom,
            self.right_atom,
            self.block_chunk_size,
        )
        return (
            per_spin.sum(dim=-1),
            operators.select(-3, 0),
            operators.select(-3, 1),
        )

    def operator(
        self, alpha: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return production-sign Fock contributions ``V_x=-K``."""

        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta THC densities disagree")
        densities = torch.stack((alpha, beta), dim=-3)
        _, operators = self._single_operator_energy(densities, operator=True)
        assert operators is not None
        return operators.select(-3, 0), operators.select(-3, 1)

    def response_action(
        self, *densities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the density-independent Hessian of the quadratic scalar.

        The compact two-argument form is convenient for direct use.  The
        four-argument form matches :class:`IntegralFreeDeformationExchange`:
        the first two tensors are the base deformations and are deliberately
        ignored because this functional is exactly quadratic in density.
        """

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError("response_action expects two or four density tensors")
        return self.operator(delta_alpha, delta_beta)

    def _one_sided_operator(self, density: torch.Tensor) -> torch.Tensor:
        """Apply the oriented linear THC map without Hermitian symmetrization.

        The scalar energy is evaluated only on physical Hermitian density
        matrices.  Restricted TDA additionally needs the oriented action on a
        generally non-Hermitian occupied--virtual transition density.  Each
        stored unordered atom pair therefore contributes both its ``AB`` and
        ``BA`` orientations explicitly; using a transpose of the first action
        would be valid only for a symmetric input density.
        """

        self._validate_density(density)
        result = torch.zeros_like(density)
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = self.left_atom[start:stop]
            right_indices = self.right_atom[start:stop]
            c_left = self.chart_by_atom.index_select(0, left_indices)
            c_right = self.chart_by_atom.index_select(0, right_indices)
            coupling = self.coupling_blocks[start:stop]

            left_density = torch.einsum("bpi,...ij->...bpj", c_left, density)
            gamma_lr = torch.einsum(
                "...bpi,bqi->...bpq", left_density, c_right
            )
            action_lr = gamma_lr * coupling
            right_action = torch.einsum(
                "...bpq,bqj->...bpj", action_lr, c_right
            )
            result = result - torch.einsum(
                "bpi,...bpj->...ij", c_left, right_action
            )

            off_rows = self._off_diagonal_rows[start // chunk_size]
            if off_rows.numel():
                c_left_off = c_left.index_select(0, off_rows)
                c_right_off = c_right.index_select(0, off_rows)
                coupling_ba = coupling.index_select(0, off_rows).mT
                right_density = torch.einsum(
                    "bpi,...ij->...bpj", c_right_off, density
                )
                gamma_rl = torch.einsum(
                    "...bpi,bqi->...bpq", right_density, c_left_off
                )
                action_rl = gamma_rl * coupling_ba
                left_action = torch.einsum(
                    "...bpq,bqj->...bpj", action_rl, c_left_off
                )
                result = result - torch.einsum(
                    "bpi,...bpj->...ij", c_right_off, left_action
                )
        return result

    def one_sided_response_action(
        self, *densities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the oriented non-Hermitian exchange map required by TDA."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError(
                "one_sided_response_action expects two or four density tensors"
            )
        stacked = torch.stack((delta_alpha, delta_beta), dim=-3)
        actions = self._one_sided_operator(stacked)
        return actions.select(-3, 0), actions.select(-3, 1)

    def _projected_one_sided(
        self,
        density: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the oriented map directly in a requested orbital block."""

        self._validate_density(density)
        if (
            left_orbitals.ndim != 2
            or right_orbitals.ndim != 2
            or left_orbitals.shape[0] != self.chart_by_atom.shape[-1]
            or right_orbitals.shape[0] != self.chart_by_atom.shape[-1]
        ):
            raise ValueError("orbital projectors and THC chart disagree")
        result = density.new_zeros(
            *density.shape[:-2], left_orbitals.shape[-1], right_orbitals.shape[-1]
        )
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = self.left_atom[start:stop]
            right_indices = self.right_atom[start:stop]
            c_left = self.chart_by_atom.index_select(0, left_indices)
            c_right = self.chart_by_atom.index_select(0, right_indices)
            coupling = self.coupling_blocks[start:stop]
            gamma_lr = torch.einsum(
                "bpi,...ij,bqj->...bpq", c_left, density, c_right
            )
            projected_left = c_left @ left_orbitals
            projected_right = c_right @ right_orbitals
            result = result - torch.einsum(
                "bpl,...bpq,bqr->...lr",
                projected_left,
                gamma_lr * coupling,
                projected_right,
            )

            off_rows = self._off_diagonal_rows[start // chunk_size]
            if off_rows.numel():
                c_left_off = c_left.index_select(0, off_rows)
                c_right_off = c_right.index_select(0, off_rows)
                gamma_rl = torch.einsum(
                    "bpi,...ij,bqj->...bpq",
                    c_right_off,
                    density,
                    c_left_off,
                )
                result = result - torch.einsum(
                    "bpl,...bpq,bqr->...lr",
                    c_right_off @ left_orbitals,
                    gamma_rl * coupling.index_select(0, off_rows).mT,
                    c_left_off @ right_orbitals,
                )
        return result

    def _projected_orbital_one_sided(
        self,
        amplitude: torch.Tensor,
        occupied_by_atom: torch.Tensor,
        virtual_by_atom: torch.Tensor,
    ) -> torch.Tensor:
        """Apply an OV transition directly from chart-projected orbitals.

        For ``D=C_o X C_v^T``, every collocation contraction factors as
        ``chart @ D @ chart.T = (chart @ C_o) @ X @ (chart @ C_v).T``.
        Preparing the two projected orbital tables once per geometry avoids
        repeating AO-space THC projections in every Davidson action.  The
        resulting algebra is exactly the same oriented quadratic map as
        :meth:`_projected_one_sided`.
        """

        atoms, points, _ = self.chart_by_atom.shape
        if (amplitude.ndim < 2 or occupied_by_atom.shape[:2] != (atoms, points)
                or virtual_by_atom.shape[:2] != (atoms, points)
                or amplitude.shape[-2] != occupied_by_atom.shape[-1]
                or amplitude.shape[-1] != virtual_by_atom.shape[-1]):
            raise ValueError("OV amplitudes and chart-projected orbitals disagree")
        result = amplitude.new_zeros(
            *amplitude.shape[:-2], amplitude.shape[-2], amplitude.shape[-1]
        )
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_indices = self.left_atom[start:stop]
            right_indices = self.right_atom[start:stop]
            left_occupied = occupied_by_atom.index_select(0, left_indices)
            right_virtual = virtual_by_atom.index_select(0, right_indices)
            coupling = self.coupling_blocks[start:stop]
            gamma_lr = torch.einsum(
                "bpi,...ij,bqj->...bpq", left_occupied, amplitude, right_virtual
            )
            result = result - torch.einsum(
                "bpl,...bpq,bqr->...lr",
                left_occupied,
                gamma_lr * coupling,
                right_virtual,
            )

            off_rows = self._off_diagonal_rows[start // chunk_size]
            if off_rows.numel():
                right_occupied = occupied_by_atom.index_select(
                    0, right_indices.index_select(0, off_rows)
                )
                left_virtual = virtual_by_atom.index_select(
                    0, left_indices.index_select(0, off_rows)
                )
                gamma_rl = torch.einsum(
                    "bpi,...ij,bqj->...bpq",
                    right_occupied,
                    amplitude,
                    left_virtual,
                )
                result = result - torch.einsum(
                    "bpl,...bpq,bqr->...lr",
                    right_occupied,
                    gamma_rl * coupling.index_select(0, off_rows).mT,
                    left_virtual,
                )
        return result

    def projected_response_action(
        self,
        *densities: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the Hermitian response directly in an orbital block."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError("projected_response_action expects two or four densities")
        stacked = torch.stack((delta_alpha, delta_beta), dim=-3)
        actions = self._projected_one_sided(
            stacked, left_orbitals, right_orbitals
        )
        return actions.select(-3, 0), actions.select(-3, 1)

    def projected_one_sided_response_action(
        self,
        *densities: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the oriented TDA map without constructing a dense Fock."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError(
                "projected_one_sided_response_action expects two or four densities"
            )
        stacked = torch.stack((delta_alpha, delta_beta), dim=-3)
        actions = self._projected_one_sided(
            stacked, left_orbitals, right_orbitals
        )
        return actions.select(-3, 0), actions.select(-3, 1)

    def assert_integral_free(self) -> None:
        """Assert the construction contract by construction.

        The bound context owns only a collocation chart and already-assembled
        analytic cell-interaction blocks.  It has no handle from which an ERI,
        RI metric, or three-centre integral could be requested.
        """


@dataclass(frozen=True)
class LocalAOAtomLocalDualTHCContext:
    r"""THC context whose atom-owned collocation charts have local AO support.

    ``chart_by_atom`` has shape ``[atoms, points, local_aos]`` and
    ``ao_indices_by_atom`` maps its last axis into the molecular AO basis.
    Rows may be padded by repeating any valid AO index provided the
    corresponding chart columns are exactly zero.  At bounded density and a
    fixed chart-support cutoff, ``local_aos`` and the number of retained atom
    pairs are bounded.  The electronic contractions are consequently linear
    in atom count; a dense returned Fock matrix remains a deliberately
    separate ``O(N_AO^2)`` compatibility boundary.

    This class represents exactly the same quadratic scalar as
    :class:`AtomLocalDualTHCContext` when its local charts are lossless.  It
    performs no integral, RI, metric, or global auxiliary operation.
    """

    chart_by_atom: torch.Tensor
    ao_indices_by_atom: torch.Tensor
    ao_dimension: int
    coupling_blocks: torch.Tensor
    left_atom: torch.Tensor
    right_atom: torch.Tensor
    block_chunk_size: int = 16
    high_precision_energy_reduction: bool = False

    def __post_init__(self) -> None:
        atoms, points, local_aos = self.chart_by_atom.shape
        if self.ao_indices_by_atom.shape != (atoms, local_aos):
            raise ValueError("local THC chart and AO index table disagree")
        if self.ao_indices_by_atom.dtype != torch.long:
            raise ValueError("local THC AO indices must use torch.long")
        if int(self.ao_dimension) < 1:
            raise ValueError("molecular AO dimension must be positive")
        if torch.any(self.ao_indices_by_atom < 0) or torch.any(
            self.ao_indices_by_atom >= int(self.ao_dimension)
        ):
            raise ValueError("local THC AO index lies outside the molecular basis")
        blocks = int(self.left_atom.numel())
        if self.right_atom.shape != self.left_atom.shape:
            raise ValueError("left/right local THC atom-pair indices disagree")
        if self.coupling_blocks.shape != (blocks, points, points):
            raise ValueError("local THC coupling blocks have the wrong shape")
        if int(self.block_chunk_size) < 1:
            raise ValueError("local THC block chunk size must be positive")

    @classmethod
    def from_dense(
        cls,
        context: AtomLocalDualTHCContext,
        active_ao_by_atom: torch.Tensor,
        *,
        block_chunk_size: int = 16,
    ) -> "LocalAOAtomLocalDualTHCContext":
        """Compress an exactly zero-masked dense chart into padded local rows."""

        chart = context.chart_by_atom
        if active_ao_by_atom.shape != (chart.shape[0], chart.shape[-1]):
            raise ValueError("active AO mask and dense THC chart disagree")
        mask = active_ao_by_atom.to(device=chart.device, dtype=torch.bool)
        inactive = chart.masked_select(~mask[:, None, :])
        if inactive.numel() and bool(inactive.abs().max() > 0.0):
            raise ValueError("inactive dense THC chart columns must be exactly zero")
        counts = mask.sum(dim=-1)
        local_aos = int(counts.max().item())
        if local_aos < 1:
            raise ValueError("every atom-local THC chart must retain at least one AO")
        indices = torch.zeros(
            chart.shape[0], local_aos, dtype=torch.long, device=chart.device
        )
        local = chart.new_zeros(chart.shape[0], chart.shape[1], local_aos)
        for atom in range(chart.shape[0]):
            selected = torch.nonzero(mask[atom], as_tuple=False).flatten()
            count = int(selected.numel())
            indices[atom, :count] = selected
            local[atom, :, :count] = chart[atom].index_select(-1, selected)
        return cls(
            chart_by_atom=local,
            ao_indices_by_atom=indices,
            ao_dimension=int(chart.shape[-1]),
            coupling_blocks=context.coupling_blocks,
            left_atom=context.left_atom,
            right_atom=context.right_atom,
            block_chunk_size=block_chunk_size,
            high_precision_energy_reduction=context.high_precision_energy_reduction,
        )

    def _validate_density(self, density: torch.Tensor) -> None:
        if density.ndim < 2 or density.shape[-2:] != (
            int(self.ao_dimension),
            int(self.ao_dimension),
        ):
            raise ValueError("density and local THC AO dimension disagree")

    def _single_operator_energy(
        self, density: torch.Tensor, *, operator: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._validate_density(density)
        density = 0.5 * (density + density.mT)
        leading = density.shape[:-2]
        flat_density = density.reshape(-1, self.ao_dimension, self.ao_dimension)
        result = torch.zeros(
            flat_density.shape[0],
            dtype=(
                torch.float64
                if self.high_precision_energy_reduction
                else flat_density.dtype
            ),
            device=flat_density.device,
        )
        fock_flat = (
            flat_density.new_zeros(flat_density.shape[0], self.ao_dimension**2)
            if operator
            else None
        )
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_atom = self.left_atom[start:stop]
            right_atom = self.right_atom[start:stop]
            left_index = self.ao_indices_by_atom.index_select(0, left_atom)
            right_index = self.ao_indices_by_atom.index_select(0, right_atom)
            c_left = self.chart_by_atom.index_select(0, left_atom)
            c_right = self.chart_by_atom.index_select(0, right_atom)

            # Gather only the density rectangle touched by the two local AO
            # charts.  The temporary is [electronic batch, pair, M, M], with
            # M bounded by the fixed physical chart cutoff.
            local_density = flat_density[
                :, left_index[:, :, None], right_index[:, None, :]
            ]
            gamma = torch.einsum(
                "bpi,kbij,bqj->kbpq", c_left, local_density, c_right
            )
            action = gamma * self.coupling_blocks[start:stop][None]
            diagonal = left_atom == right_atom
            energy_weight = torch.where(
                diagonal, gamma.new_tensor(0.5), gamma.new_tensor(1.0)
            )
            energy_integrand = gamma * action
            if self.high_precision_energy_reduction:
                energy_integrand = energy_integrand.to(torch.float64)
                energy_weight = energy_weight.to(torch.float64)
            result = result - torch.sum(
                torch.sum(energy_integrand, dim=(-2, -1)) * energy_weight[None],
                dim=-1,
            )

            if fock_flat is not None:
                cross = torch.einsum(
                    "bpi,kbpq,bqj->kbij", c_left, action, c_right
                )
                linear = (
                    left_index[:, :, None] * self.ao_dimension
                    + right_index[:, None, :]
                ).reshape(-1)
                fock_flat = fock_flat.index_add(
                    1, linear, -cross.reshape(flat_density.shape[0], -1)
                )
                off = (~diagonal).to(cross)[None, :, None, None]
                reverse_linear = (
                    right_index[:, :, None] * self.ao_dimension
                    + left_index[:, None, :]
                ).reshape(-1)
                fock_flat = fock_flat.index_add(
                    1,
                    reverse_linear,
                    -(cross.mT * off).reshape(flat_density.shape[0], -1),
                )

        result = result.reshape(leading)
        if fock_flat is None:
            return result, None
        fock = fock_flat.reshape(*leading, self.ao_dimension, self.ao_dimension)
        return result, 0.5 * (fock + fock.mT)

    def energy(self, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta local THC densities disagree")
        per_spin, _ = self._single_operator_energy(
            torch.stack((alpha, beta), dim=-3), operator=False
        )
        return per_spin.sum(dim=-1)

    def energy_operator(
        self, alpha: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if alpha.shape != beta.shape:
            raise ValueError("alpha/beta local THC densities disagree")
        per_spin, operators = self._single_operator_energy(
            torch.stack((alpha, beta), dim=-3), operator=True
        )
        assert operators is not None
        return per_spin.sum(dim=-1), operators.select(-3, 0), operators.select(-3, 1)

    def operator(
        self, alpha: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _energy, alpha_operator, beta_operator = self.energy_operator(alpha, beta)
        return alpha_operator, beta_operator

    def response_action(
        self, *densities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError("response_action expects two or four density tensors")
        return self.operator(delta_alpha, delta_beta)

    def _one_sided_operator(self, density: torch.Tensor) -> torch.Tensor:
        """Apply the oriented THC map using only atom-local AO rectangles."""

        self._validate_density(density)
        leading = density.shape[:-2]
        flat_density = density.reshape(-1, self.ao_dimension, self.ao_dimension)
        fock_flat = flat_density.new_zeros(
            flat_density.shape[0], self.ao_dimension**2
        )
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_atom = self.left_atom[start:stop]
            right_atom = self.right_atom[start:stop]
            left_index = self.ao_indices_by_atom.index_select(0, left_atom)
            right_index = self.ao_indices_by_atom.index_select(0, right_atom)
            c_left = self.chart_by_atom.index_select(0, left_atom)
            c_right = self.chart_by_atom.index_select(0, right_atom)
            coupling = self.coupling_blocks[start:stop]

            local_lr = flat_density[
                :, left_index[:, :, None], right_index[:, None, :]
            ]
            gamma_lr = torch.einsum(
                "bpi,kbij,bqj->kbpq", c_left, local_lr, c_right
            )
            action_lr = gamma_lr * coupling[None]
            cross_lr = torch.einsum(
                "bpi,kbpq,bqj->kbij", c_left, action_lr, c_right
            )
            linear_lr = (
                left_index[:, :, None] * self.ao_dimension
                + right_index[:, None, :]
            ).reshape(-1)
            fock_flat = fock_flat.index_add(
                1, linear_lr, -cross_lr.reshape(flat_density.shape[0], -1)
            )

            off_diagonal = left_atom != right_atom
            if bool(off_diagonal.any()):
                left_index_off = left_index[off_diagonal]
                right_index_off = right_index[off_diagonal]
                c_left_off = c_left[off_diagonal]
                c_right_off = c_right[off_diagonal]
                local_rl = flat_density[
                    :,
                    right_index_off[:, :, None],
                    left_index_off[:, None, :],
                ]
                gamma_rl = torch.einsum(
                    "bpi,kbij,bqj->kbpq",
                    c_right_off,
                    local_rl,
                    c_left_off,
                )
                action_rl = gamma_rl * coupling[off_diagonal].mT[None]
                cross_rl = torch.einsum(
                    "bpi,kbpq,bqj->kbij",
                    c_right_off,
                    action_rl,
                    c_left_off,
                )
                linear_rl = (
                    right_index_off[:, :, None] * self.ao_dimension
                    + left_index_off[:, None, :]
                ).reshape(-1)
                fock_flat = fock_flat.index_add(
                    1,
                    linear_rl,
                    -cross_rl.reshape(flat_density.shape[0], -1),
                )
        return fock_flat.reshape(*leading, self.ao_dimension, self.ao_dimension)

    def one_sided_response_action(
        self, *densities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the oriented non-Hermitian exchange map required by TDA."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError(
                "one_sided_response_action expects two or four density tensors"
            )
        stacked = torch.stack((delta_alpha, delta_beta), dim=-3)
        actions = self._one_sided_operator(stacked)
        return actions.select(-3, 0), actions.select(-3, 1)

    def _projected_one_sided(
        self,
        density: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the oriented map in an orbital block from local AO charts."""

        self._validate_density(density)
        if (
            left_orbitals.ndim != 2
            or right_orbitals.ndim != 2
            or left_orbitals.shape[0] != int(self.ao_dimension)
            or right_orbitals.shape[0] != int(self.ao_dimension)
        ):
            raise ValueError("orbital projectors and local THC AO dimension disagree")
        leading = density.shape[:-2]
        flat_density = density.reshape(-1, self.ao_dimension, self.ao_dimension)
        result = flat_density.new_zeros(
            flat_density.shape[0], left_orbitals.shape[-1], right_orbitals.shape[-1]
        )
        blocks = int(self.left_atom.numel())
        chunk_size = min(int(self.block_chunk_size), max(1, blocks))
        for start in range(0, blocks, chunk_size):
            stop = min(start + chunk_size, blocks)
            left_atom = self.left_atom[start:stop]
            right_atom = self.right_atom[start:stop]
            left_index = self.ao_indices_by_atom.index_select(0, left_atom)
            right_index = self.ao_indices_by_atom.index_select(0, right_atom)
            c_left = self.chart_by_atom.index_select(0, left_atom)
            c_right = self.chart_by_atom.index_select(0, right_atom)
            coupling = self.coupling_blocks[start:stop]
            local_lr = flat_density[
                :, left_index[:, :, None], right_index[:, None, :]
            ]
            gamma_lr = torch.einsum(
                "bpi,kbij,bqj->kbpq", c_left, local_lr, c_right
            )
            result = result - torch.einsum(
                "bpl,kbpq,bqr->klr",
                torch.einsum(
                    "bpi,bil->bpl", c_left, left_orbitals[left_index]
                ),
                gamma_lr * coupling[None],
                torch.einsum(
                    "bqi,bir->bqr", c_right, right_orbitals[right_index]
                ),
            )

            off_diagonal = left_atom != right_atom
            if bool(off_diagonal.any()):
                left_index_off = left_index[off_diagonal]
                right_index_off = right_index[off_diagonal]
                c_left_off = c_left[off_diagonal]
                c_right_off = c_right[off_diagonal]
                local_rl = flat_density[
                    :,
                    right_index_off[:, :, None],
                    left_index_off[:, None, :],
                ]
                gamma_rl = torch.einsum(
                    "bpi,kbij,bqj->kbpq",
                    c_right_off,
                    local_rl,
                    c_left_off,
                )
                result = result - torch.einsum(
                    "bpl,kbpq,bqr->klr",
                    torch.einsum(
                        "bpi,bil->bpl",
                        c_right_off,
                        left_orbitals[right_index_off],
                    ),
                    gamma_rl * coupling[off_diagonal].mT[None],
                    torch.einsum(
                        "bqi,bir->bqr",
                        c_left_off,
                        right_orbitals[left_index_off],
                    ),
                )
        return result.reshape(
            *leading, left_orbitals.shape[-1], right_orbitals.shape[-1]
        )

    def projected_response_action(
        self,
        *densities: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the Hermitian response directly in an orbital block."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError("projected_response_action expects two or four densities")
        actions = self._projected_one_sided(
            torch.stack((delta_alpha, delta_beta), dim=-3),
            left_orbitals,
            right_orbitals,
        )
        return actions.select(-3, 0), actions.select(-3, 1)

    def projected_one_sided_response_action(
        self,
        *densities: torch.Tensor,
        left_orbitals: torch.Tensor,
        right_orbitals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the oriented TDA map without a dense compatibility Fock."""

        if len(densities) == 2:
            delta_alpha, delta_beta = densities
        elif len(densities) == 4:
            _base_alpha, _base_beta, delta_alpha, delta_beta = densities
        else:
            raise TypeError(
                "projected_one_sided_response_action expects two or four densities"
            )
        actions = self._projected_one_sided(
            torch.stack((delta_alpha, delta_beta), dim=-3),
            left_orbitals,
            right_orbitals,
        )
        return actions.select(-3, 0), actions.select(-3, 1)

    def assert_integral_free(self) -> None:
        """Assert the zero-ERI/RI construction contract by construction."""
