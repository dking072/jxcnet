"""FHI-aims-style atom-centred Hartree electrostatics.

This module implements the finite-system authority path.  The electronic
density is split into accurately
tabulated spherical free atoms and a molecular deformation density.  The
deformation density is projected on atom-centred real spherical harmonics,
reconstructed on dense one-dimensional radial meshes, and solved with the
exact radial Coulomb Green function.  A Gaussian Ewald multipole is then
subtracted from every radial component and added back analytically.

The implementation deliberately contains no learned Coulomb kernel and no
global Poisson solve.  All operations are ordinary differentiable PyTorch
tensor algebra.  The finite-system implementation supports ``l <= 6``; the
periodic reciprocal-space sum of the resulting atomic multipoles is a
separate execution backend.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn

from model.nao.solid_harmonics import real_spherical_harmonics

__all__ = [
    "AimsHartreeConfig",
    "AimsHartreeEvaluation",
    "AimsHartreeFockEvaluation",
    "AimsHartreeRadialResult",
    "FiniteAimsHartree",
    "FiniteAimsHartreeFock",
    "FreeAtomReferenceBank",
    "FreeAtomRadialTable",
    "PromolecularHartreePairTable",
    "atom_centered_density",
    "atom_centered_potential",
    "dense_radial_mesh",
    "deposit_deformation_density",
    "deformation_moments_from_grid",
    "kernel_deposit_deformation_density",
    "project_deformation_density",
    "radial_hartree_solve",
    "reconstruct_radial_density",
    "reconstruct_scattered_deformation_density",
    "reconstruct_spoke_deformation_density",
    "screened_multipole_radial",
]


def _component_degrees(maximum_degree: int, *, device: torch.device) -> torch.Tensor:
    return torch.cat(
        [
            torch.full((2 * degree + 1,), degree, dtype=torch.long, device=device)
            for degree in range(maximum_degree + 1)
        ]
    )


def _all_harmonics(direction: torch.Tensor, maximum_degree: int) -> torch.Tensor:
    return torch.cat(
        [real_spherical_harmonics(degree, direction) for degree in range(maximum_degree + 1)],
        dim=-1,
    )


def _segment_sum(
    values: torch.Tensor,
    labels: torch.Tensor,
    segments: int,
    *,
    dim: int = 1,
) -> torch.Tensor:
    shape = list(values.shape)
    shape[dim] = int(segments)
    output = values.new_zeros(shape)
    return output.index_add(dim, labels, values)


def _cumulative_trapezoid(values: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Prefix integral on the last-but-one radial dimension."""

    spacing = radius[1:] - radius[:-1]
    segment = 0.5 * (values[..., :-1, :] + values[..., 1:, :]) * spacing.reshape(
        *((1,) * (values.ndim - 2)), -1, 1
    )
    zero = values[..., :1, :].new_zeros(values.shape[:-2] + (1, values.shape[-1]))
    return torch.cat((zero, torch.cumsum(segment, dim=-2)), dim=-2)


def _reverse_cumulative_trapezoid(values: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    spacing = radius[1:] - radius[:-1]
    segment = 0.5 * (values[..., :-1, :] + values[..., 1:, :]) * spacing.reshape(
        *((1,) * (values.ndim - 2)), -1, 1
    )
    zero = values[..., :1, :].new_zeros(values.shape[:-2] + (1, values.shape[-1]))
    suffix = torch.flip(torch.cumsum(torch.flip(segment, dims=(-2,)), dim=-2), dims=(-2,))
    return torch.cat((suffix, zero), dim=-2)


def dense_radial_mesh(
    points: int,
    maximum_radius_bohr: float,
    *,
    logarithmic_strength: float = 7.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Dense origin-containing logarithmic radial work mesh."""

    if points < 8:
        raise ValueError("the radial work mesh requires at least eight points")
    if maximum_radius_bohr <= 0.0 or logarithmic_strength <= 0.0:
        raise ValueError("radial mesh controls must be positive")
    unit = torch.linspace(0.0, 1.0, int(points), dtype=dtype, device=device)
    strength = unit.new_tensor(float(logarithmic_strength))
    return float(maximum_radius_bohr) * torch.expm1(strength * unit) / torch.expm1(strength)


def _hermite_derivative(values: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    slope = (values[..., 1:, :] - values[..., :-1, :]) / (
        radius[1:] - radius[:-1]
    ).reshape(*((1,) * (values.ndim - 2)), -1, 1)
    derivative = torch.empty_like(values)
    derivative[..., 0, :] = slope[..., 0, :]
    derivative[..., -1, :] = slope[..., -1, :]
    if values.shape[-2] > 2:
        left = (radius[1:-1] - radius[:-2]).reshape(
            *((1,) * (values.ndim - 2)), -1, 1
        )
        right = (radius[2:] - radius[1:-1]).reshape(
            *((1,) * (values.ndim - 2)), -1, 1
        )
        derivative[..., 1:-1, :] = (
            right * slope[..., :-1, :] + left * slope[..., 1:, :]
        ) / (left + right)
    return derivative


def _cubic_hermite_evaluate(
    radius: torch.Tensor,
    values: torch.Tensor,
    query: torch.Tensor,
    *,
    outside_value: float = 0.0,
) -> torch.Tensor:
    """C1 radial interpolation, linear in ``values``.

    ``values`` has shape ``[..., radial, channel]`` and ``query`` has the same
    leading dimensions followed by an arbitrary point dimension.
    """

    if radius.ndim != 1 or values.shape[-2] != radius.numel():
        raise ValueError("radial interpolation shapes do not agree")
    derivative = _hermite_derivative(values, radius)
    index = torch.searchsorted(radius, query.detach(), right=True) - 1
    index = index.clamp(0, radius.numel() - 2)
    leading = values.shape[:-2]
    if query.shape[:-1] != leading:
        raise ValueError("radial query leading dimensions do not agree")
    flat_values = values.reshape(-1, values.shape[-2], values.shape[-1])
    flat_derivative = derivative.reshape_as(flat_values)
    flat_query = query.reshape(-1, query.shape[-1])
    flat_index = index.reshape_as(flat_query)
    batch_index = torch.arange(flat_values.shape[0], device=query.device)[:, None]
    y0 = flat_values[batch_index, flat_index]
    y1 = flat_values[batch_index, flat_index + 1]
    d0 = flat_derivative[batch_index, flat_index]
    d1 = flat_derivative[batch_index, flat_index + 1]
    x0 = radius[flat_index]
    x1 = radius[flat_index + 1]
    spacing = x1 - x0
    t = (flat_query - x0) / spacing
    t2 = t.square()
    t3 = t2 * t
    result = (
        (2.0 * t3 - 3.0 * t2 + 1.0)[..., None] * y0
        + (t3 - 2.0 * t2 + t)[..., None] * spacing[..., None] * d0
        + (-2.0 * t3 + 3.0 * t2)[..., None] * y1
        + (t3 - t2)[..., None] * spacing[..., None] * d1
    )
    inside = (flat_query >= radius[0]) & (flat_query <= radius[-1])
    result = torch.where(
        inside[..., None], result, result.new_full((), float(outside_value))
    )
    return result.reshape(query.shape + (values.shape[-1],))


def _batched_cubic_hermite_evaluate(
    nodes: torch.Tensor,
    values: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Evaluate batch-specific Hermite splines at a shared query mesh.

    The finite-difference slopes are linear in ``values``.  Indices are only
    the local spline topology; within a topology region the operation is
    differentiable with respect to both the moving knots and their values.
    """

    if nodes.ndim != 2 or values.shape[:2] != nodes.shape:
        raise ValueError("batched Hermite knots and values do not agree")
    if query.ndim != 1:
        raise ValueError("batched Hermite query must be one dimensional")
    if bool(torch.any(nodes[:, 1:] <= nodes[:, :-1])):
        raise ValueError("batched Hermite knots must increase strictly")
    spacing = nodes[:, 1:] - nodes[:, :-1]
    slope = (values[:, 1:] - values[:, :-1]) / spacing[..., None]
    derivative = torch.empty_like(values)
    derivative[:, 0] = slope[:, 0]
    derivative[:, -1] = slope[:, -1]
    if nodes.shape[1] > 2:
        left = spacing[:, :-1, None]
        right = spacing[:, 1:, None]
        derivative[:, 1:-1] = (
            right * slope[:, :-1] + left * slope[:, 1:]
        ) / (left + right)
    expanded_query = query[None].expand(nodes.shape[0], -1)
    index = torch.searchsorted(nodes.detach(), expanded_query.detach(), right=True) - 1
    index = index.clamp(0, nodes.shape[1] - 2)
    batch_index = torch.arange(nodes.shape[0], device=nodes.device)[:, None]
    x0 = nodes[batch_index, index]
    x1 = nodes[batch_index, index + 1]
    y0 = values[batch_index, index]
    y1 = values[batch_index, index + 1]
    d0 = derivative[batch_index, index]
    d1 = derivative[batch_index, index + 1]
    interval = x1 - x0
    t = (expanded_query - x0) / interval
    t2 = t.square()
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0)[..., None] * y0
        + (t3 - 2.0 * t2 + t)[..., None] * interval[..., None] * d0
        + (-2.0 * t3 + 3.0 * t2)[..., None] * y1
        + (t3 - t2)[..., None] * interval[..., None] * d1
    )


@dataclass(frozen=True)
class AimsHartreeConfig:
    maximum_degree: int = 4
    radial_work_points: int = 512
    radial_maximum_bohr: float = 30.0
    radial_logarithmic_strength: float = 7.0
    reconstruction_width_factor: float = 1.35
    reconstruction_ridge: float = 1.0e-10
    outer_taper_fraction: float = 0.85
    ewald_radius_bohr: float = 3.5
    compensation_width_bohr: float = 2.5
    scattered_reconstruction_ridge: float = 1.0e-9
    scattered_radial_scale_bohr: float = 2.0
    irregular_reconstruction: str = "deposit"
    kernel_deposition_width_factor: float = 0.75

    def __post_init__(self) -> None:
        if not 0 <= self.maximum_degree <= 6:
            raise ValueError("FHI-aims Hartree angular cutoff must lie in [0,6]")
        if self.radial_work_points < 8:
            raise ValueError("radial_work_points must be at least eight")
        if self.radial_maximum_bohr <= 0.0 or self.radial_logarithmic_strength <= 0.0:
            raise ValueError("radial work-grid controls must be positive")
        if self.reconstruction_width_factor <= 0.0 or self.reconstruction_ridge < 0.0:
            raise ValueError("radial reconstruction controls are invalid")
        if not 0.0 < self.outer_taper_fraction < 1.0:
            raise ValueError("outer_taper_fraction must lie in (0,1)")
        if self.ewald_radius_bohr <= 0.0 or self.compensation_width_bohr <= 0.0:
            raise ValueError("Ewald and compensation widths must be positive")
        if self.scattered_reconstruction_ridge < 0.0:
            raise ValueError("scattered reconstruction ridge must be nonnegative")
        if self.scattered_radial_scale_bohr <= 0.0:
            raise ValueError("scattered radial scale must be positive")
        if self.irregular_reconstruction not in {"spoke", "kernel", "deposit", "fit"}:
            raise ValueError(
                "irregular_reconstruction must be spoke, kernel, deposit, or fit"
            )
        if self.kernel_deposition_width_factor <= 0.0:
            raise ValueError("kernel deposition width factor must be positive")



def _format_kind(tag: object) -> str:
    """A table's format tag without its package namespace: tables written before the package was renamed carry
    an older namespace prefix (``<namespace>.<kind>.v<n>``); current tables are written as ``<kind>.v<n>``."""
    text = str(tag or "")
    parts = text.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else text


@dataclass(frozen=True)
class FreeAtomRadialTable:
    atomic_number: int
    electron_count: float
    radius_bohr: torch.Tensor
    density: torch.Tensor
    hartree_potential: torch.Tensor
    density_matrix: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.atomic_number <= 0 or self.electron_count < 0.0:
            raise ValueError("invalid free-atom identity")
        if self.radius_bohr.ndim != 1 or self.radius_bohr.numel() < 4:
            raise ValueError("free-atom radius must be a one-dimensional table")
        if self.density.shape != self.radius_bohr.shape:
            raise ValueError("free-atom density table has the wrong shape")
        if self.hartree_potential.shape != self.radius_bohr.shape:
            raise ValueError("free-atom potential table has the wrong shape")
        if self.density_matrix is not None:
            if self.density_matrix.ndim != 2 or (
                self.density_matrix.shape[0] != self.density_matrix.shape[1]
            ):
                raise ValueError("free-atom density matrix must be square")
            if not torch.allclose(
                self.density_matrix,
                self.density_matrix.mT,
                atol=1.0e-12,
                rtol=1.0e-12,
            ):
                raise ValueError("free-atom density matrix must be symmetric")
        if bool(torch.any(self.radius_bohr[1:] <= self.radius_bohr[:-1])):
            raise ValueError("free-atom radial knots must increase strictly")

    @classmethod
    def from_density(
        cls,
        atomic_number: int,
        electron_count: float,
        radius_bohr: torch.Tensor,
        density: torch.Tensor,
        density_matrix: torch.Tensor | None = None,
    ) -> "FreeAtomRadialTable":
        """Build a spherical free-atom table from a normalized radial density."""

        rho = density.reshape(1, 1, -1, 1) * math.sqrt(4.0 * math.pi)
        solved = radial_hartree_solve(radius_bohr, rho, maximum_degree=0)
        potential = solved.full_potential[0, 0, :, 0] / math.sqrt(4.0 * math.pi)
        return cls(
            int(atomic_number),
            float(electron_count),
            radius_bohr,
            density,
            potential,
            density_matrix,
        )

    def _evaluate(self, values: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        shaped = values.reshape(*((1,) * (distance.ndim - 1)), -1, 1).expand(
            distance.shape[:-1] + (values.numel(), 1)
        )
        return _cubic_hermite_evaluate(
            self.radius_bohr.to(distance), shaped.to(distance), distance, outside_value=0.0
        )[..., 0]

    def evaluate_density(self, distance: torch.Tensor) -> torch.Tensor:
        return self._evaluate(self.density, distance)

    def evaluate_potential(self, distance: torch.Tensor) -> torch.Tensor:
        # Outside the tabulated density support the spherical potential is its
        # exact electron-count monopole rather than zero.
        inside = self._evaluate(self.hartree_potential, distance)
        tail = float(self.electron_count) / distance.clamp_min(1.0e-30)
        return torch.where(distance <= self.radius_bohr[-1].to(distance), inside, tail)

    def payload(self) -> dict[str, object]:
        payload = {
            "atomic_number": int(self.atomic_number),
            "electron_count": float(self.electron_count),
            "radius_bohr": self.radius_bohr.detach().cpu(),
            "density": self.density.detach().cpu(),
            "hartree_potential": self.hartree_potential.detach().cpu(),
        }
        if self.density_matrix is not None:
            payload["density_matrix"] = self.density_matrix.detach().cpu()
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "FreeAtomRadialTable":
        return cls(
            atomic_number=int(payload["atomic_number"]),
            electron_count=float(payload["electron_count"]),
            radius_bohr=torch.as_tensor(payload["radius_bohr"]),
            density=torch.as_tensor(payload["density"]),
            hartree_potential=torch.as_tensor(payload["hartree_potential"]),
            density_matrix=(
                torch.as_tensor(payload["density_matrix"])
                if "density_matrix" in payload
                else None
            ),
        )


class FreeAtomReferenceBank:
    """Species-indexed immutable spherical free-atom references."""

    def __init__(self, tables: Mapping[int, FreeAtomRadialTable]) -> None:
        self.tables = {int(number): table for number, table in tables.items()}
        for number, table in self.tables.items():
            if number != table.atomic_number:
                raise ValueError("free-atom table key and atomic number disagree")

    def electron_counts(self, atomic_numbers: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        output = reference.new_empty(atomic_numbers.shape)
        for number in torch.unique(atomic_numbers).tolist():
            if int(number) not in self.tables:
                raise KeyError(f"missing free-atom table for Z={number}")
            output[atomic_numbers == int(number)] = self.tables[int(number)].electron_count
        return output

    def density(
        self,
        points: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        displacement = points[:, :, None, :] - positions[:, None, :, :]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        total = points.new_zeros(points.shape[:2])
        for atom, number in enumerate(atomic_numbers.tolist()):
            total = total + self.tables[int(number)].evaluate_density(distance[..., atom])
        return total

    def potential(
        self,
        points: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        """Hartree potential of the superposed spherical free atoms."""

        displacement = points[:, :, None, :] - positions[:, None, :, :]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        total = points.new_zeros(points.shape[:2])
        for atom, number in enumerate(atomic_numbers.tolist()):
            total = total + self.tables[int(number)].evaluate_potential(
                distance[..., atom]
            )
        return total

    def self_hartree_energy(
        self,
        atomic_numbers: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Geometry-independent spherical free-atom self energy."""

        total = reference.new_zeros(())
        for number in atomic_numbers.tolist():
            table = self.tables.get(int(number))
            if table is None:
                raise KeyError(f"missing free-atom table for Z={number}")
            radius = table.radius_bohr.to(reference)
            density = table.density.to(reference)
            potential = table.hartree_potential.to(reference)
            total = total + 2.0 * math.pi * torch.trapezoid(
                radius.square() * density * potential,
                radius,
            )
        return total

    @staticmethod
    def _gauss_legendre(
        points: int, reference: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if points < 2:
            raise ValueError("Gauss-Legendre order must be at least two")
        index = torch.arange(1, points, device=reference.device, dtype=reference.dtype)
        off_diagonal = index / torch.sqrt(4.0 * index.square() - 1.0)
        jacobi = reference.new_zeros((points, points))
        jacobi.diagonal(1).copy_(off_diagonal)
        jacobi.diagonal(-1).copy_(off_diagonal)
        nodes, vectors = torch.linalg.eigh(jacobi)
        weights = 2.0 * vectors[0].square()
        return nodes, weights

    def promolecular_hartree_energy(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        angular_points: int = 48,
        include_self: bool = False,
        pair_block: int = 16,
    ) -> torch.Tensor:
        """Exact spherical free-atom pair energy by radial convolution.

        Every interatomic pair is evaluated in both density/potential
        directions and averaged, which removes the residual asymmetry of the
        tabulated radial interpolation.  At non-overlapping separation this
        reduces exactly to ``N_A N_B / R_AB``.  Both unbatched ``[atom,3]``
        and batched ``[batch,atom,3]`` positions are accepted.  Pair blocking
        bounds the radial-angular convolution workspace during B8 training.
        """

        unbatched = positions.ndim == 2
        if unbatched:
            positions = positions.unsqueeze(0)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        if pair_block < 1:
            raise ValueError("pair block must be positive")
        numbers = torch.as_tensor(
            atomic_numbers, dtype=torch.long, device="cpu"
        )
        if numbers.shape != positions.shape[1:2]:
            raise ValueError("atomic_numbers must have shape [atom]")
        nodes, angular_weights = self._gauss_legendre(
            angular_points, positions
        )
        pair_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for left in range(numbers.numel()):
            for right in range(left + 1, numbers.numel()):
                key = (int(numbers[left]), int(numbers[right]))
                if key[0] not in self.tables or key[1] not in self.tables:
                    missing = key[0] if key[0] not in self.tables else key[1]
                    raise KeyError(f"missing free-atom table for Z={missing}")
                pair_groups.setdefault(key, []).append((left, right))

        total = positions.new_zeros(positions.shape[0])
        if include_self:
            total = total + self.self_hartree_energy(numbers, positions)
        for (left_number, right_number), pairs in pair_groups.items():
            left_index = torch.as_tensor(
                [pair[0] for pair in pairs],
                dtype=torch.long,
                device=positions.device,
            )
            right_index = torch.as_tensor(
                [pair[1] for pair in pairs],
                dtype=torch.long,
                device=positions.device,
            )
            distance = torch.linalg.vector_norm(
                positions[:, left_index] - positions[:, right_index], dim=-1
            )

            def directed(
                density_table: FreeAtomRadialTable,
                potential_table: FreeAtomRadialTable,
            ) -> torch.Tensor:
                radius = density_table.radius_bohr.to(positions)
                density_values = density_table.density.to(positions)
                pieces = []
                for start in range(0, len(pairs), pair_block):
                    block_distance = distance[:, start : start + pair_block]
                    separation = torch.sqrt(
                        (
                            radius[None, None, :, None].square()
                            + block_distance[:, :, None, None].square()
                            + 2.0
                            * radius[None, None, :, None]
                            * block_distance[:, :, None, None]
                            * nodes[None, None, None, :]
                        ).clamp_min(1.0e-30)
                    )
                    batches, pair_count = block_distance.shape
                    potential = potential_table.evaluate_potential(
                        separation.reshape(batches * pair_count, -1)
                    ).reshape(
                        batches,
                        pair_count,
                        radius.numel(),
                        angular_points,
                    )
                    angular_average = torch.sum(
                        potential * angular_weights[None, None, None, :],
                        dim=-1,
                    )
                    pieces.append(
                        2.0
                        * math.pi
                        * torch.trapezoid(
                            density_values[None, None]
                            * radius[None, None].square()
                            * angular_average,
                            radius,
                            dim=-1,
                        )
                    )
                return torch.cat(pieces, dim=-1)

            left = self.tables[left_number]
            right = self.tables[right_number]
            total = total + 0.5 * torch.sum(
                directed(left, right) + directed(right, left),
                dim=-1,
            )
        return total[0] if unbatched else total

    def promolecular_hartree_force(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        angular_points: int = 48,
        pair_block: int = 16,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """Force of the spherical promolecular Hartree reference."""

        input_requires_grad = positions.requires_grad
        differentiable_positions = (
            positions
            if input_requires_grad
            else positions.detach().clone().requires_grad_(True)
        )
        energy = self.promolecular_hartree_energy(
            differentiable_positions,
            atomic_numbers,
            angular_points=angular_points,
            pair_block=pair_block,
        )
        (gradient,) = torch.autograd.grad(
            energy.sum(),
            differentiable_positions,
            create_graph=create_graph,
        )
        force = -gradient
        return force if input_requires_grad or create_graph else force.detach()

    def promolecular_density_matrix(
        self,
        atomic_numbers: torch.Tensor,
        ao_slices: torch.Tensor,
        reference: torch.Tensor,
        overlap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble the block-diagonal spherical free-atom AO density.

        ``ao_slices`` accepts either PySCF's full ``[atom,4]`` shell/AO slice
        table or its final ``[atom,2]`` AO start/stop columns.  The stored
        atomic matrices are basis-specific, so their dimensions are checked
        against every molecular AO block before assembly.
        """

        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long, device="cpu")
        slices = torch.as_tensor(ao_slices, dtype=torch.long, device="cpu")
        if numbers.ndim != 1 or slices.ndim != 2 or slices.shape[0] != numbers.numel():
            raise ValueError("atomic numbers and AO slices have incompatible shapes")
        if slices.shape[1] == 4:
            slices = slices[:, 2:]
        elif slices.shape[1] != 2:
            raise ValueError("ao_slices must have shape [atom,2] or [atom,4]")
        if slices.numel() == 0 or int(slices[0, 0]) != 0:
            raise ValueError("AO slices must begin at zero")
        if bool(torch.any(slices[:, 1] < slices[:, 0])) or bool(
            torch.any(slices[1:, 0] != slices[:-1, 1])
        ):
            raise ValueError("AO slices must form contiguous nonnegative blocks")
        ao_count = int(slices[-1, 1])
        output = reference.new_zeros((ao_count, ao_count))
        if overlap is not None and overlap.shape != (ao_count, ao_count):
            raise ValueError(
                f"overlap has shape {tuple(overlap.shape)}, expected "
                f"{(ao_count, ao_count)}"
            )
        for atom, number in enumerate(numbers.tolist()):
            table = self.tables.get(int(number))
            if table is None:
                raise KeyError(f"missing free-atom table for Z={number}")
            if table.density_matrix is None:
                raise ValueError(
                    f"free-atom table for Z={number} has no AO density matrix; "
                    "regenerate the reference bank"
                )
            start, stop = (int(value) for value in slices[atom].tolist())
            expected = (stop - start, stop - start)
            if tuple(table.density_matrix.shape) != expected:
                raise ValueError(
                    f"free-atom AO block for Z={number} has shape "
                    f"{tuple(table.density_matrix.shape)}, expected {expected}; "
                    "the molecular and atomic basis definitions differ"
                )
            block = table.density_matrix.to(reference)
            if overlap is not None:
                overlap_block = overlap[start:stop, start:stop].to(reference)
                count = torch.sum(block * overlap_block.mT)
                if not bool(torch.isfinite(count)) or float(count) <= 0.0:
                    raise ValueError(
                        f"free-atom AO density for Z={number} has invalid overlap trace"
                    )
                block = block * (float(table.electron_count) / count)
            output[start:stop, start:stop] = block
        return output

    def payload(self) -> dict[str, object]:
        return {
            "format": "fhi_aims_free_atoms.v2",
            "tables": {str(number): table.payload() for number, table in self.tables.items()},
        }

    def save(self, path: str) -> None:
        torch.save(self.payload(), path)

    @classmethod
    def load(cls, path: str) -> "FreeAtomReferenceBank":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if _format_kind(payload.get("format")) not in {"fhi_aims_free_atoms.v1", "fhi_aims_free_atoms.v2"}:
            raise ValueError("unrecognized free-atom table format")
        return cls(
            {
                int(number): FreeAtomRadialTable.from_payload(table)
                for number, table in payload["tables"].items()
            }
        )


class PromolecularHartreePairTable:
    """Differentiable species-pair table of the exact spherical reference.

    The expensive radial/angular convolution is performed once when the table
    is generated.  Runtime energy and forces use the same C1 Hermite
    interpolant as the free-atom radial tables, so B8 learned-J training never
    retains the convolution graph.
    """

    def __init__(
        self,
        radius_bohr: torch.Tensor,
        pair_energies: Mapping[tuple[int, int], torch.Tensor],
        self_energies: Mapping[int, torch.Tensor],
        electron_counts: Mapping[int, float],
        *,
        kernel_part: str = "full",
        range_separation_omega_bohr_inverse: float | None = None,
    ) -> None:
        if radius_bohr.ndim != 1 or radius_bohr.numel() < 4:
            raise ValueError("promolecular pair table needs a one-dimensional mesh")
        if float(radius_bohr[0]) != 0.0 or bool(
            torch.any(radius_bohr[1:] <= radius_bohr[:-1])
        ):
            raise ValueError("promolecular pair mesh must start at zero and increase")
        self.radius_bohr = radius_bohr.detach().cpu()
        self.pair_energies = {
            tuple(sorted((int(pair[0]), int(pair[1])))): value.detach().cpu()
            for pair, value in pair_energies.items()
        }
        self.self_energies = {
            int(number): torch.as_tensor(value).detach().cpu()
            for number, value in self_energies.items()
        }
        self.electron_counts = {
            int(number): float(value) for number, value in electron_counts.items()
        }
        if kernel_part not in {"full", "short"}:
            raise ValueError("promolecular pair kernel must be 'full' or 'short'")
        if kernel_part == "short" and (
            range_separation_omega_bohr_inverse is None
            or not math.isfinite(float(range_separation_omega_bohr_inverse))
            or float(range_separation_omega_bohr_inverse) <= 0.0
        ):
            raise ValueError("short-range pair table requires a positive omega")
        self.kernel_part = str(kernel_part)
        self.range_separation_omega_bohr_inverse = (
            None
            if range_separation_omega_bohr_inverse is None
            else float(range_separation_omega_bohr_inverse)
        )
        for pair, value in self.pair_energies.items():
            if value.shape != self.radius_bohr.shape:
                raise ValueError(f"promolecular pair table {pair} has the wrong shape")
            if pair[0] not in self.electron_counts or pair[1] not in self.electron_counts:
                raise ValueError(f"promolecular pair table {pair} lacks electron counts")

    @classmethod
    def from_reference_bank(
        cls,
        bank: FreeAtomReferenceBank,
        atomic_numbers: torch.Tensor,
        *,
        maximum_radius_bohr: float = 30.0,
        spacing_bohr: float = 0.025,
        angular_points: int = 48,
        batch_size: int = 32,
        device: torch.device | str = "cpu",
        range_separation_omega_bohr_inverse: float | None = None,
        reciprocal_points: int = 8193,
        reciprocal_cutoff_factor: float = 12.0,
    ) -> "PromolecularHartreePairTable":
        if maximum_radius_bohr <= 0.0 or spacing_bohr <= 0.0 or batch_size < 1:
            raise ValueError("invalid promolecular pair-table controls")
        numbers = sorted({int(value) for value in atomic_numbers.tolist()})
        compile_device = torch.device(device)
        points = int(math.ceil(maximum_radius_bohr / spacing_bohr)) + 1
        radius = torch.linspace(
            0.0,
            maximum_radius_bohr,
            points,
            dtype=torch.float64,
            device=compile_device,
        )
        pair_energies: dict[tuple[int, int], torch.Tensor] = {}
        for left_offset, left in enumerate(numbers):
            for right in numbers[left_offset:]:
                values = []
                pair_numbers = torch.tensor([left, right], dtype=torch.long)
                for start in range(0, points, batch_size):
                    distance = radius[start : start + batch_size]
                    positions = torch.zeros(
                        distance.numel(),
                        2,
                        3,
                        dtype=radius.dtype,
                        device=radius.device,
                    )
                    positions[:, 1, 0] = distance
                    with torch.no_grad():
                        values.append(
                            bank.promolecular_hartree_energy(
                                positions,
                                pair_numbers,
                                angular_points=angular_points,
                                pair_block=1,
                            )
                        )
                pair_energies[(left, right)] = torch.cat(values).cpu()
        omega = range_separation_omega_bohr_inverse
        if omega is None:
            reference = radius.new_zeros(())
            self_energies = {
                number: bank.self_hartree_energy(
                    torch.tensor([number], dtype=torch.long), reference
                ).cpu()
                for number in numbers
            }
            kernel_part = "full"
        else:
            omega = float(omega)
            if (
                not math.isfinite(omega)
                or omega <= 0.0
                or int(reciprocal_points) < 257
                or float(reciprocal_cutoff_factor) < 6.0
            ):
                raise ValueError("invalid range-separated pair-table controls")
            wave = torch.linspace(
                0.0,
                float(reciprocal_cutoff_factor) * omega,
                int(reciprocal_points),
                dtype=radius.dtype,
                device=radius.device,
            )
            form_factors: dict[int, torch.Tensor] = {}
            for number in numbers:
                source = bank.tables[number]
                source_radius = source.radius_bohr.to(radius)
                source_density = source.density.to(radius)
                form_factors[number] = 4.0 * math.pi * torch.trapezoid(
                    source_radius[None].square()
                    * source_density[None]
                    * torch.sinc(
                        wave[:, None] * source_radius[None] / math.pi
                    ),
                    source_radius,
                    dim=-1,
                )
            damping = torch.exp(-wave.square() / (4.0 * omega * omega))
            radius_tile = max(1, 4_000_000 // max(1, wave.numel()))
            for pair, full in tuple(pair_energies.items()):
                spectral = (
                    damping
                    * form_factors[pair[0]]
                    * form_factors[pair[1]]
                )
                long_range = []
                for start in range(0, radius.numel(), radius_tile):
                    local_radius = radius[start : start + radius_tile]
                    long_range.append(
                        (2.0 / math.pi)
                        * torch.trapezoid(
                            spectral[None]
                            * torch.sinc(
                                local_radius[:, None] * wave[None] / math.pi
                            ),
                            wave,
                            dim=-1,
                        )
                    )
                pair_energies[pair] = (
                    full.to(radius) - torch.cat(long_range)
                ).cpu()
            self_energies = {
                number: 0.5 * pair_energies[(number, number)][0]
                for number in numbers
            }
            kernel_part = "short"
        electron_counts = {
            number: bank.tables[number].electron_count for number in numbers
        }
        return cls(
            radius.cpu(),
            pair_energies,
            self_energies,
            electron_counts,
            kernel_part=kernel_part,
            range_separation_omega_bohr_inverse=omega,
        )

    def energy(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        include_self: bool = True,
    ) -> torch.Tensor:
        unbatched = positions.ndim == 2
        if unbatched:
            positions = positions.unsqueeze(0)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long, device="cpu")
        if numbers.shape != positions.shape[1:2]:
            raise ValueError("atomic_numbers must have shape [atom]")
        total = positions.new_zeros(positions.shape[0])
        if include_self:
            for number in numbers.tolist():
                if int(number) not in self.self_energies:
                    raise KeyError(f"missing free-atom self energy for Z={number}")
                total = total + self.self_energies[int(number)].to(positions)
        pair_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for left in range(numbers.numel()):
            for right in range(left + 1, numbers.numel()):
                key = tuple(sorted((int(numbers[left]), int(numbers[right]))))
                pair_groups.setdefault(key, []).append((left, right))
        radius = self.radius_bohr.to(positions)
        for pair, atom_pairs in pair_groups.items():
            if pair not in self.pair_energies:
                raise KeyError(f"missing promolecular pair table for Z={pair}")
            first = torch.tensor(
                [value[0] for value in atom_pairs],
                dtype=torch.long,
                device=positions.device,
            )
            second = torch.tensor(
                [value[1] for value in atom_pairs],
                dtype=torch.long,
                device=positions.device,
            )
            distance = torch.linalg.vector_norm(
                positions[:, first] - positions[:, second], dim=-1
            )
            values = self.pair_energies[pair].to(positions)
            expanded = values[None, :, None].expand(positions.shape[0], -1, -1)
            interpolated = _cubic_hermite_evaluate(
                radius,
                expanded,
                distance,
                outside_value=0.0,
            )[..., 0]
            tail = (
                self.electron_counts[pair[0]]
                * self.electron_counts[pair[1]]
                / distance.clamp_min(1.0e-30)
                if self.kernel_part == "full"
                else torch.zeros_like(distance)
            )
            interpolated = torch.where(
                distance <= radius[-1], interpolated, tail
            )
            total = total + interpolated.sum(dim=-1)
        return total[0] if unbatched else total

    def force(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        differentiable_positions = (
            positions
            if positions.requires_grad
            else positions.detach().clone().requires_grad_(True)
        )
        energy = self.energy(differentiable_positions, atomic_numbers)
        (gradient,) = torch.autograd.grad(
            energy.sum(), differentiable_positions, create_graph=create_graph
        )
        force = -gradient
        return force if positions.requires_grad or create_graph else force.detach()

    def periodic_energy(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell: torch.Tensor,
        *,
        include_self: bool = False,
    ) -> torch.Tensor:
        """Promolecular pair energy using minimum-image periodic distances.

        This is intended for neutral-atom control variates, where the
        electron-electron pair table is subtracted from the matching ionic
        ``q_A q_B/R`` interaction.  Their difference is short ranged; the
        minimum-image form is therefore exact once the table has reached its
        monopole tail before half the shortest cell vector.
        """

        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError("periodic pair positions must have shape [atom,3]")
        if cell.shape != (3, 3):
            raise ValueError("periodic pair cell must have shape [3,3]")
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long, device="cpu")
        if numbers.shape != positions.shape[:1]:
            raise ValueError("periodic pair atomic numbers disagree")
        total = positions.new_zeros(())
        if include_self:
            for number in numbers.tolist():
                total = total + self.self_energies[int(number)].to(positions)
        inverse_cell = torch.linalg.inv(cell.to(positions))
        radius = self.radius_bohr.to(positions)
        # Group atom pairs by species and contract every group at once.  The
        # previous scalar Python loop was harmless for a dimer but became a
        # recurring MD bottleneck for periodic condensed systems.
        pair_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for left in range(len(numbers)):
            for right in range(left + 1, len(numbers)):
                pair = tuple(sorted((int(numbers[left]), int(numbers[right]))))
                pair_groups.setdefault(pair, []).append((left, right))
        for pair, atom_pairs in pair_groups.items():
            first = torch.tensor(
                [indices[0] for indices in atom_pairs],
                dtype=torch.long,
                device=positions.device,
            )
            second = torch.tensor(
                [indices[1] for indices in atom_pairs],
                dtype=torch.long,
                device=positions.device,
            )
            displacement = positions[first] - positions[second]
            fractional = displacement @ inverse_cell
            fractional = fractional - torch.round(fractional.detach())
            distance = torch.linalg.vector_norm(
                fractional @ cell.to(positions), dim=-1
            )
            values = self.pair_energies[pair].to(positions)
            shaped = values.reshape(1, -1, 1)
            interpolated = _cubic_hermite_evaluate(
                radius,
                shaped,
                distance.reshape(1, -1),
                outside_value=0.0,
            )[0, :, 0]
            tail = (
                self.electron_counts[pair[0]]
                * self.electron_counts[pair[1]]
                / distance.clamp_min(1.0e-30)
                if self.kernel_part == "full"
                else torch.zeros_like(distance)
            )
            total = total + torch.where(
                distance <= radius[-1], interpolated, tail
            ).sum()
        return total

    def periodic_force(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        differentiable = (
            positions
            if positions.requires_grad
            else positions.detach().clone().requires_grad_(True)
        )
        energy = self.periodic_energy(
            differentiable, atomic_numbers, cell, include_self=False
        )
        (gradient,) = torch.autograd.grad(
            energy, differentiable, create_graph=create_graph
        )
        force = -gradient
        return force if positions.requires_grad or create_graph else force.detach()

    def payload(self) -> dict[str, object]:
        return {
            "format": "promolecular_hartree_pair_table.v2",
            "radius_bohr": self.radius_bohr,
            "pair_energies": {
                f"{left}:{right}": value
                for (left, right), value in self.pair_energies.items()
            },
            "self_energies": self.self_energies,
            "electron_counts": self.electron_counts,
            "kernel_part": self.kernel_part,
            "range_separation_omega_bohr_inverse": (
                self.range_separation_omega_bohr_inverse
            ),
        }

    def save(self, path: str) -> None:
        torch.save(self.payload(), path)

    @classmethod
    def load(cls, path: str) -> "PromolecularHartreePairTable":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if _format_kind(payload.get("format")) not in {
            "promolecular_hartree_pair_table.v1",
            "promolecular_hartree_pair_table.v2",
        }:
            raise ValueError("unrecognized promolecular Hartree pair-table format")
        return cls(
            torch.as_tensor(payload["radius_bohr"]),
            {
                tuple(int(value) for value in key.split(":")): torch.as_tensor(table)
                for key, table in payload["pair_energies"].items()
            },
            {
                int(number): torch.as_tensor(value)
                for number, value in payload["self_energies"].items()
            },
            {
                int(number): float(value)
                for number, value in payload["electron_counts"].items()
            },
            kernel_part=str(payload.get("kernel_part", "full")),
            range_separation_omega_bohr_inverse=payload.get(
                "range_separation_omega_bohr_inverse"
            ),
        )


@dataclass(frozen=True)
class AimsHartreeRadialResult:
    full_potential: torch.Tensor
    moments: torch.Tensor


def radial_hartree_solve(
    radius: torch.Tensor,
    radial_density: torch.Tensor,
    *,
    maximum_degree: int,
) -> AimsHartreeRadialResult:
    """Exact cumulative-integral radial Hartree solve through ``l_max``.

    ``radial_density`` has shape ``[batch, atom, radial, (l_max+1)^2]`` in
    PySCF's orthonormal real-spherical convention.
    """

    if radius.ndim != 1 or radius.numel() != radial_density.shape[-2]:
        raise ValueError("radial Hartree density and mesh do not agree")
    channels = (int(maximum_degree) + 1) ** 2
    if radial_density.shape[-1] != channels:
        raise ValueError("radial Hartree angular-channel count is wrong")
    if bool(torch.any(radius[1:] <= radius[:-1])) or float(radius[0]) != 0.0:
        raise ValueError("radial Hartree mesh must start at zero and increase")
    potential = torch.zeros_like(radial_density)
    moments = radial_density.new_empty(radial_density.shape[:-2] + (channels,))
    offset = 0
    safe_radius = radius.clone()
    safe_radius[0] = 1.0
    for degree in range(maximum_degree + 1):
        width = 2 * degree + 1
        density = radial_density[..., offset : offset + width]
        inner_integrand = radius.pow(degree + 2).reshape(
            *((1,) * (density.ndim - 2)), -1, 1
        ) * density
        outer_integrand = safe_radius.pow(1 - degree).reshape(
            *((1,) * (density.ndim - 2)), -1, 1
        ) * density
        outer_integrand = outer_integrand.clone()
        outer_integrand[..., 0, :] = 0.0
        inner = _cumulative_trapezoid(inner_integrand, radius)
        outer = _reverse_cumulative_trapezoid(outer_integrand, radius)
        prefactor = 4.0 * math.pi / (2 * degree + 1)
        inverse = torch.where(
            radius > 0.0,
            radius.pow(-(degree + 1)),
            torch.zeros_like(radius),
        )
        value = prefactor * (
            inverse.reshape(*((1,) * (density.ndim - 2)), -1, 1) * inner
            + radius.pow(degree).reshape(*((1,) * (density.ndim - 2)), -1, 1) * outer
        )
        if degree == 0:
            value[..., 0, :] = prefactor * outer[..., 0, :]
        else:
            value[..., 0, :] = 0.0
        potential[..., offset : offset + width] = value
        moments[..., offset : offset + width] = prefactor * inner[..., -1, :]
        offset += width
    return AimsHartreeRadialResult(potential, moments)


def screened_multipole_radial(
    radius: torch.Tensor,
    degree: int,
    omega_bohr_inverse: float | torch.Tensor,
) -> torch.Tensor:
    """Regular Gaussian-screened unit multipole with a bare far tail.

    The screening density is proportional to ``r^l exp(-omega^2 r^2)`` and
    normalized so that the exterior radial potential is ``r^(-l-1)``.  For
    ``l=0`` this reduces exactly to ``erf(omega*r)/r``.
    """

    if degree < 0:
        raise ValueError("multipole degree must be nonnegative")
    omega = torch.as_tensor(
        omega_bohr_inverse, dtype=radius.dtype, device=radius.device
    )
    if bool(torch.any(omega <= 0.0)):
        raise ValueError("multipole screening exponent must be positive")
    square = (omega * radius).square()
    shape = float(degree) + 1.5
    regularized_gamma = torch.special.gammainc(radius.new_tensor(shape), square)
    safe_radius = radius.clamp_min(torch.finfo(radius.dtype).tiny ** 0.25)
    first = regularized_gamma * safe_radius.pow(-(degree + 1))
    second = (
        radius.pow(degree)
        * omega.pow(2 * degree + 1)
        * torch.exp(-square)
        / math.gamma(shape)
    )
    result = first + second
    if degree == 0:
        origin = 2.0 * omega / math.sqrt(math.pi)
    else:
        origin = torch.zeros_like(omega)
    return torch.where(radius == 0.0, origin, result)


def project_deformation_density(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    angular_weights: torch.Tensor,
    partition: torch.Tensor,
    *,
    maximum_degree: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project one atom-centred angular rule per radial shell.

    ``angular_weights`` must contain only the angular ``dOmega`` measure; the
    Becke partition is supplied separately and is applied exactly once.
    """

    if deformation_density.shape != coordinates.shape[:2]:
        raise ValueError("deformation density and coordinates do not agree")
    if angular_weights.shape != deformation_density.shape or partition.shape != deformation_density.shape:
        raise ValueError("angular/partition weights have the wrong shape")
    if point_shells.shape != (coordinates.shape[1],):
        raise ValueError("point shell labels have the wrong shape")
    if int(point_shells.max()) >= shell_atoms.numel():
        raise ValueError("point shell label is out of range")
    owner = shell_atoms[point_shells]
    displacement = coordinates - positions[:, owner]
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    direction = displacement / radius[..., None].clamp_min(1.0e-30)
    harmonics = _all_harmonics(direction, maximum_degree)
    shell_count = int(shell_atoms.numel())
    coefficient = _segment_sum(
        (
            angular_weights
            * partition
            * deformation_density
        )[..., None]
        * harmonics,
        point_shells,
        shell_count,
    )
    shell_measure = _segment_sum(angular_weights, point_shells, shell_count)
    shell_radius = _segment_sum(angular_weights * radius, point_shells, shell_count) / shell_measure.clamp_min(
        1.0e-30
    )
    return shell_radius, coefficient


def reconstruct_radial_density(
    shell_radius: torch.Tensor,
    shell_density: torch.Tensor,
    shell_atoms: torch.Tensor,
    work_radius: torch.Tensor,
    *,
    atoms: int,
    maximum_degree: int,
    width_factor: float = 1.35,
    ridge: float = 1.0e-10,
    taper_fraction: float = 0.85,
    coordinate_scale_bohr: float = 2.0,
) -> torch.Tensor:
    """Local cubic reconstruction respecting ``rho_lm(r)=O(r^l)``."""

    if shell_radius.shape != shell_density.shape[:2]:
        raise ValueError("shell radii and density samples do not agree")
    if shell_atoms.shape != (shell_radius.shape[1],):
        raise ValueError("shell atom labels have the wrong shape")
    channels = (maximum_degree + 1) ** 2
    if shell_density.shape[-1] != channels:
        raise ValueError("shell density angular channels are wrong")
    if not 0.0 < taper_fraction < 1.0:
        raise ValueError("radial taper fraction must lie in (0,1)")
    if coordinate_scale_bohr <= 0.0:
        raise ValueError("radial reconstruction coordinate scale must be positive")
    batch = shell_radius.shape[0]
    output = shell_density.new_zeros(batch, atoms, work_radius.numel(), channels)
    component_degree = _component_degrees(maximum_degree, device=shell_density.device)
    outer = work_radius[-1]
    # Retained as API-compatible configuration knobs for earlier RBF
    # prototypes; the stable local spline needs neither regularization knob.
    _ = (width_factor, ridge)
    taper_x = ((work_radius / outer - taper_fraction) / (1.0 - taper_fraction)).clamp(0.0, 1.0)
    taper = 1.0 - (6.0 * taper_x.pow(5) - 15.0 * taper_x.pow(4) + 10.0 * taper_x.pow(3))
    for atom in range(atoms):
        selection = torch.nonzero(shell_atoms == atom).flatten()
        if selection.numel() < 2:
            raise ValueError("each atom needs at least two radial shells")
        node = shell_radius[:, selection]
        sample = shell_density[:, selection]
        powers = component_degree.to(node.dtype)
        regularized = sample / node[..., None].clamp_min(1.0e-12).pow(powers)
        # Finite origin extrapolation and an explicit zero outer boundary.
        augmented_node = torch.cat(
            (node.new_zeros(batch, 1), node, outer.expand(batch, 1)), dim=-1
        )
        augmented_value = torch.cat(
            (regularized[:, :1], regularized, regularized.new_zeros(batch, 1, channels)),
            dim=1,
        )
        # A global Gaussian RBF solve becomes badly conditioned when sparse
        # learned shells cluster near the origin.  The local Hermite form is
        # C1, linear in the sampled density, and has bounded support per
        # interval.  ``width_factor`` and ``ridge`` remain API-compatible
        # controls for checkpoint/config replay; they are intentionally not
        # needed by this stable reconstruction.
        # Interpolate in a compactified radial coordinate.  Raw M4 shells are
        # nearly logarithmic; a cubic spline in linear ``r`` spans interval
        # ratios above 10 near the core and develops large harmless-looking
        # overshoots that become enormous after the r^2 volume integral.
        radial_scale = float(coordinate_scale_bohr)
        compact_node = augmented_node / (augmented_node + radial_scale)
        compact_work = work_radius / (work_radius + radial_scale)
        radial_regularized = _batched_cubic_hermite_evaluate(
            compact_node, augmented_value, compact_work
        )
        radial = radial_regularized * work_radius[None, :, None].pow(powers[None, None])
        output[:, atom] = radial * taper[None, :, None]
    return output


def reconstruct_spoke_deformation_density(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    angular_weights: torch.Tensor,
    partition: torch.Tensor,
    work_radius: torch.Tensor,
    *,
    maximum_degree: int,
    radial_scale_bohr: float = 2.0,
) -> torch.Tensor:
    """Interpolate each learned radial spoke before angular projection.

    Direct-CDF grids retain a common Lebedev direction topology, but every
    direction has its own monotone radial chart.  Collapsing a nominal shell
    to one radius loses that information, while depositing the samples as
    point charges introduces artificial high-angular-order structure.  This
    routine first reconstructs the smooth scalar deformation density along
    each spoke and only then performs the ordinary FHI-aims ``lm`` angular
    projection on the shared dense radial mesh.
    """

    if deformation_density.shape != coordinates.shape[:2]:
        raise ValueError("spoke density and coordinates do not agree")
    if angular_weights.shape != deformation_density.shape:
        raise ValueError("spoke angular weights have the wrong shape")
    if partition.shape != deformation_density.shape:
        raise ValueError("spoke partition weights have the wrong shape")
    if radial_scale_bohr <= 0.0:
        raise ValueError("spoke radial scale must be positive")
    atoms = positions.shape[1]
    batch = deformation_density.shape[0]
    channels = (maximum_degree + 1) ** 2
    output = deformation_density.new_zeros(
        batch, atoms, work_radius.numel(), channels
    )
    owner = shell_atoms[point_shells]
    outer = work_radius[-1]
    compact_work = work_radius / (work_radius + float(radial_scale_bohr))
    for atom in range(atoms):
        atom_shells = torch.nonzero(shell_atoms == atom).flatten()
        if atom_shells.numel() < 2:
            raise ValueError("every atom needs at least two learned radial slots")
        shell_points = [
            torch.nonzero(point_shells == int(shell)).flatten()
            for shell in atom_shells.tolist()
        ]
        points_per_shell = shell_points[0].numel()
        if points_per_shell < (maximum_degree + 1) ** 2:
            raise ValueError("angular rule is too small for requested Hartree degree")
        if any(points.numel() != points_per_shell for points in shell_points):
            raise ValueError("spoke reconstruction requires one angular rule per slot")
        point_index = torch.stack(shell_points)
        if not bool(torch.all(owner[point_index] == atom)):
            raise ValueError("spoke topology has inconsistent atom ownership")
        displacement = coordinates[:, point_index] - positions[:, atom, None, None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        # The prepared learned grid is normally stored in float32.  Recovering
        # a unit direction by subtracting the nucleus at the innermost core
        # point amplifies coordinate rounding, whereas the outer slot carries
        # the same spoke direction with a much healthier displacement scale.
        reference_direction = direction[:, -1]
        direction_error = torch.linalg.vector_norm(
            direction - reference_direction[:, None], dim=-1
        ).amax()
        if float(direction_error.detach()) > 2.0e-3:
            raise ValueError(
                "radial slots do not share a common angular spoke topology: "
                f"{float(direction_error.detach()):.3e}"
            )
        # [batch,spoke,slot], increasing independently on every spoke.
        node = radius.permute(0, 2, 1)
        if bool(torch.any(node[..., 1:] <= node[..., :-1])):
            raise ValueError("learned spoke radii must increase strictly")
        value = (
            deformation_density[:, point_index] * partition[:, point_index]
        ).permute(0, 2, 1)
        spoke_weight = angular_weights[:, point_index[0]]
        origin = torch.sum(spoke_weight * value[..., 0], dim=-1) / spoke_weight.sum(
            dim=-1
        ).clamp_min(1.0e-30)
        origin = origin[:, None, None].expand(-1, points_per_shell, 1)
        last = node[..., -1]
        if bool(torch.any(last >= outer)):
            raise ValueError("learned spoke extends beyond the radial work mesh")
        tail = last + 0.5 * (outer - last)
        outer_node = outer.expand_as(last)
        augmented_node = torch.cat(
            (
                node.new_zeros(batch, points_per_shell, 1),
                node,
                tail[..., None],
                outer_node[..., None],
            ),
            dim=-1,
        )
        augmented_value = torch.cat(
            (
                origin,
                value,
                value.new_zeros(batch, points_per_shell, 2),
            ),
            dim=-1,
        )
        flat_node = augmented_node.reshape(-1, augmented_node.shape[-1])
        flat_value = augmented_value.reshape(-1, augmented_value.shape[-1], 1)
        compact_node = flat_node / (flat_node + float(radial_scale_bohr))
        interpolated = _batched_cubic_hermite_evaluate(
            compact_node, flat_value, compact_work
        )[..., 0].reshape(batch, points_per_shell, work_radius.numel())
        harmonics = _all_harmonics(reference_direction, maximum_degree)
        output[:, atom] = torch.einsum(
            "bp,bpr,bpc->brc",
            spoke_weight,
            interpolated,
            harmonics,
        )
    return output


def deformation_moments_from_grid(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    atomic_integration_weights: torch.Tensor,
    partition: torch.Tensor,
    *,
    maximum_degree: int,
) -> torch.Tensor:
    """Exact represented atomic multipoles under the learned quadrature."""

    owner = shell_atoms[point_shells]
    atoms = positions.shape[1]
    channels = (maximum_degree + 1) ** 2
    result = deformation_density.new_zeros(
        deformation_density.shape[0], atoms, channels
    )
    molecular_weight = atomic_integration_weights * partition
    offset = 0
    for atom in range(atoms):
        selection = torch.nonzero(owner == atom).flatten()
        displacement = coordinates[:, selection] - positions[:, atom, None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        charge = (
            molecular_weight[:, selection] * deformation_density[:, selection]
        )
        for degree in range(maximum_degree + 1):
            width = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            result[:, atom, offset : offset + width] = (
                4.0
                * math.pi
                / (2 * degree + 1)
                * torch.einsum(
                    "bp,bp,bpm->bm", charge, radius.pow(degree), harmonic
                )
            )
            offset += width
        offset = 0
    return result


def _enforce_radial_moments(
    radial_density: torch.Tensor,
    work_radius: torch.Tensor,
    target_moments: torch.Tensor,
    *,
    maximum_degree: int,
    width_bohr: float,
) -> torch.Tensor:
    """Add smooth normalized Gaussian components to match all ``lm`` moments."""

    current = radial_hartree_solve(
        work_radius, radial_density, maximum_degree=maximum_degree
    ).moments
    correction = target_moments - current
    omega = 1.0 / float(width_bohr)
    basis = []
    for degree in range(maximum_degree + 1):
        shape = degree + 1.5
        normalization = (
            (2 * degree + 1)
            * omega ** (2 * degree + 3)
            / (2.0 * math.pi * math.gamma(shape))
        )
        radial = (
            normalization
            * work_radius.pow(degree)
            * torch.exp(-(omega * work_radius).square())
        )
        basis.extend([radial] * (2 * degree + 1))
    normalized_basis = torch.stack(basis, dim=-1).to(radial_density)
    return radial_density + correction[..., None, :] * normalized_basis[None, None]


def kernel_deposit_deformation_density(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    atomic_integration_weights: torch.Tensor,
    partition: torch.Tensor,
    work_radius: torch.Tensor,
    *,
    maximum_degree: int,
    width_factor: float = 0.75,
) -> torch.Tensor:
    """Conservative smooth deposition using local learned-slot widths.

    Every quadrature point contributes a regular Gaussian radial density.  Its
    width follows the adjacent nodes on the same learned spoke, and its
    normalization is chosen independently for each angular degree so the
    represented physical multipole is exact under the radial trapezoid rule.
    """

    if width_factor <= 0.0:
        raise ValueError("kernel deposition width factor must be positive")
    owner = shell_atoms[point_shells]
    atoms = positions.shape[1]
    batch = deformation_density.shape[0]
    channels = (maximum_degree + 1) ** 2
    output = deformation_density.new_zeros(
        batch, atoms, work_radius.numel(), channels
    )
    molecular_weight = atomic_integration_weights * partition
    offset = 0
    for atom in range(atoms):
        atom_shells = torch.nonzero(shell_atoms == atom).flatten()
        shell_points = [
            torch.nonzero(point_shells == int(shell)).flatten()
            for shell in atom_shells.tolist()
        ]
        points_per_shell = shell_points[0].numel()
        if any(points.numel() != points_per_shell for points in shell_points):
            raise ValueError("kernel deposition requires one angular rule per slot")
        point_index = torch.stack(shell_points)
        if not bool(torch.all(owner[point_index] == atom)):
            raise ValueError("kernel-deposition topology has inconsistent ownership")
        displacement = coordinates[:, point_index] - positions[:, atom, None, None]
        radius_by_slot = torch.linalg.vector_norm(displacement, dim=-1)
        if bool(torch.any(radius_by_slot[:, 1:] <= radius_by_slot[:, :-1])):
            raise ValueError("kernel-deposition spoke radii must increase strictly")
        direction_by_slot = displacement / radius_by_slot[..., None].clamp_min(1.0e-30)
        # [batch,slot,spoke] local radial bandwidths.
        spacing = radius_by_slot[:, 1:] - radius_by_slot[:, :-1]
        width = torch.empty_like(radius_by_slot)
        width[:, 0] = spacing[:, 0]
        width[:, -1] = spacing[:, -1]
        if width.shape[1] > 2:
            width[:, 1:-1] = 0.5 * (spacing[:, :-1] + spacing[:, 1:])
        width = (float(width_factor) * width).clamp_min(1.0e-5)
        selection = point_index.reshape(-1)
        radius = radius_by_slot.reshape(batch, -1)
        sigma = width.reshape(batch, -1)
        direction = direction_by_slot.reshape(batch, -1, 3)
        charge = (
            molecular_weight[:, selection] * deformation_density[:, selection]
        )
        delta = (work_radius[None, None] - radius[..., None]) / sigma[..., None]
        gaussian = torch.exp(-0.5 * delta.square())
        for degree in range(maximum_degree + 1):
            width_lm = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            basis = gaussian * work_radius[None, None].pow(degree)
            moment_integrand = basis * work_radius[None, None].pow(degree + 2)
            normalization = torch.trapezoid(
                moment_integrand, work_radius, dim=-1
            ).clamp_min(1.0e-300)
            kernel = basis * (
                radius.pow(degree) / normalization
            )[..., None]
            output[:, atom, :, offset : offset + width_lm] = torch.einsum(
                "bp,bpm,bpr->brm", charge, harmonic, kernel
            )
            offset += width_lm
        offset = 0
    return output


def reconstruct_scattered_deformation_density(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    atomic_integration_weights: torch.Tensor,
    partition: torch.Tensor,
    work_radius: torch.Tensor,
    *,
    maximum_degree: int,
    ridge: float = 1.0e-9,
    radial_scale_bohr: float = 2.0,
    taper_fraction: float = 0.85,
) -> torch.Tensor:
    """Conservative radial/``lm`` fit for direction-dependent shell radii.

    Direct-CDF grids place a separate radial chart on every angular spoke, so
    a nominal shell is not a sphere.  This routine fits each angular degree
    directly on the irregular points using one smooth radial basis per shell.
    A small KKT system enforces every represented physical multipole exactly,
    preventing radial fitting error from leaking into the Ewald tail.
    """

    if deformation_density.shape != coordinates.shape[:2]:
        raise ValueError("scattered density and coordinates do not agree")
    if atomic_integration_weights.shape != deformation_density.shape:
        raise ValueError("scattered atomic integration weights are wrong")
    if partition.shape != deformation_density.shape:
        raise ValueError("scattered partition weights are wrong")
    if not 0.0 < taper_fraction < 1.0:
        raise ValueError("scattered radial taper fraction must lie in (0,1)")
    owner = shell_atoms[point_shells]
    atoms = positions.shape[1]
    batch = deformation_density.shape[0]
    channels = (maximum_degree + 1) ** 2
    output = deformation_density.new_zeros(
        batch, atoms, work_radius.numel(), channels
    )
    outer = work_radius[-1]
    taper_x = ((work_radius / outer - taper_fraction) / (1.0 - taper_fraction)).clamp(
        0.0, 1.0
    )
    taper_work = 1.0 - (
        6.0 * taper_x.pow(5) - 15.0 * taper_x.pow(4) + 10.0 * taper_x.pow(3)
    )
    scale = float(radial_scale_bohr)
    offset = 0
    for atom in range(atoms):
        point_selection = torch.nonzero(owner == atom).flatten()
        shell_selection = torch.nonzero(shell_atoms == atom).flatten()
        if point_selection.numel() == 0 or shell_selection.numel() < 2:
            raise ValueError("every atom needs points on at least two shells")
        displacement = coordinates[:, point_selection] - positions[:, atom, None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        atomic_weight = atomic_integration_weights[:, point_selection]
        molecular_weight = atomic_weight * partition[:, point_selection]
        target = deformation_density[:, point_selection] * partition[:, point_selection]
        square_root_weight = atomic_weight.clamp_min(0.0).sqrt()
        shell_label = point_shells[point_selection]
        # Use the current mean radius of every topological shell only to place
        # smooth radial basis centres.  Individual point radii remain in the
        # fit and are never collapsed to that mean.
        center = deformation_density.new_empty(batch, shell_selection.numel())
        for local_shell, global_shell in enumerate(shell_selection.tolist()):
            selected = shell_label == int(global_shell)
            selected_weight = atomic_weight[:, selected]
            center[:, local_shell] = torch.sum(
                selected_weight * radius[:, selected], dim=-1
            ) / selected_weight.sum(dim=-1).clamp_min(1.0e-30)
        transformed_center = center / (center + scale)
        transformed_radius = radius / (radius + scale)
        transformed_work = work_radius / (work_radius + scale)
        center_spacing = transformed_center[:, 1:] - transformed_center[:, :-1]
        local_width = torch.empty_like(transformed_center)
        local_width[:, 0] = center_spacing[:, 0]
        local_width[:, -1] = center_spacing[:, -1]
        if local_width.shape[1] > 2:
            local_width[:, 1:-1] = 0.5 * (
                center_spacing[:, :-1] + center_spacing[:, 1:]
            )
        local_width = (1.35 * local_width).clamp_min(1.0e-3)
        radial_point = torch.exp(
            -0.5
            * (
                (transformed_radius[:, :, None] - transformed_center[:, None, :])
                / local_width[:, None, :]
            ).square()
        )
        radial_work = torch.exp(
            -0.5
            * (
                (transformed_work[None, :, None] - transformed_center[:, None, :])
                / local_width[:, None, :]
            ).square()
        ) * taper_work[None, :, None]
        for degree in range(maximum_degree + 1):
            width = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            point_basis = radial_point * (radius / scale).pow(degree)[..., None]
            work_basis = radial_work * (work_radius / scale).pow(degree)[None, :, None]
            design = torch.einsum("bpk,bpm->bpkm", point_basis, harmonic).reshape(
                batch, point_selection.numel(), -1
            )
            weighted_design = design * square_root_weight[..., None]
            weighted_target = target * square_root_weight
            gram = weighted_design.mT @ weighted_design
            diagonal_scale = torch.diagonal(gram, dim1=-2, dim2=-1).mean(dim=-1)
            gram = gram + (
                float(ridge) * diagonal_scale.clamp_min(1.0e-30)
            )[:, None, None] * torch.eye(
                gram.shape[-1], dtype=gram.dtype, device=gram.device
            )[None]
            rhs = torch.einsum("bpd,bp->bd", weighted_design, weighted_target)
            # Multipole constraint for every m component.  With orthonormal
            # Y_lm, the sparse-grid target is prefactor*sum(W*n*r^l*Y_lm).
            prefactor = 4.0 * math.pi / (2 * degree + 1)
            radial_moment = prefactor * torch.trapezoid(
                work_basis * work_radius[None, :, None].pow(degree + 2),
                work_radius,
                dim=1,
            )
            constraint = gram.new_zeros(batch, width, gram.shape[-1])
            for component in range(width):
                constraint[
                    :, component, component :: width
                ] = radial_moment
            target_moment = prefactor * torch.einsum(
                "bp,bp,bpm->bm",
                molecular_weight,
                deformation_density[:, point_selection] * radius.pow(degree),
                harmonic,
            )
            kkt = torch.cat(
                (
                    torch.cat((gram, constraint.mT), dim=-1),
                    torch.cat(
                        (
                            constraint,
                            gram.new_zeros(batch, width, width),
                        ),
                        dim=-1,
                    ),
                ),
                dim=-2,
            )
            complete_solution = torch.linalg.solve(
                kkt,
                torch.cat((rhs, target_moment), dim=-1)[..., None],
            )[..., 0]
            solution = complete_solution[..., : gram.shape[-1]]
            coefficient = solution.reshape(
                batch, shell_selection.numel(), width
            )
            output[:, atom, :, offset : offset + width] = torch.einsum(
                "bnk,bkm->bnm", work_basis, coefficient
            )
            offset += width
        offset = 0
    return output


def deposit_deformation_density(
    deformation_density: torch.Tensor,
    coordinates: torch.Tensor,
    positions: torch.Tensor,
    point_shells: torch.Tensor,
    shell_atoms: torch.Tensor,
    atomic_integration_weights: torch.Tensor,
    partition: torch.Tensor,
    work_radius: torch.Tensor,
    *,
    maximum_degree: int,
) -> torch.Tensor:
    """Conservative point-to-radial multipole deposition.

    Each learned-grid point represents the partitioned volume charge
    ``W_g * delta_n_g``.  Its angular projections are deposited between two
    dense radial nodes.  The interpolation coordinate is ``r^l`` for degree
    ``l``, so every represented multipole is conserved exactly by the radial
    trapezoid rule.  This is the irregular-spoke analogue of aims' angular
    shell projection and avoids a density-fitting inverse.
    """

    if deformation_density.shape != coordinates.shape[:2]:
        raise ValueError("deposition density and coordinates do not agree")
    if atomic_integration_weights.shape != deformation_density.shape:
        raise ValueError("deposition atomic weights are wrong")
    if partition.shape != deformation_density.shape:
        raise ValueError("deposition partition weights are wrong")
    if work_radius.ndim != 1 or float(work_radius[0]) != 0.0:
        raise ValueError("deposition work mesh must begin at zero")
    owner = shell_atoms[point_shells]
    atoms = positions.shape[1]
    batch = deformation_density.shape[0]
    channels = (maximum_degree + 1) ** 2
    output = deformation_density.new_zeros(
        batch, atoms, work_radius.numel(), channels
    )
    radial_weight = work_radius.new_empty(work_radius.shape)
    radial_weight[0] = 0.5 * (work_radius[1] - work_radius[0])
    radial_weight[-1] = 0.5 * (work_radius[-1] - work_radius[-2])
    radial_weight[1:-1] = 0.5 * (work_radius[2:] - work_radius[:-2])
    radial_volume = radial_weight * work_radius.square()
    molecular_weight = atomic_integration_weights * partition
    offset = 0
    for atom in range(atoms):
        selection = torch.nonzero(owner == atom).flatten()
        displacement = coordinates[:, selection] - positions[:, atom, None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        if bool(torch.any(radius >= work_radius[-1])):
            raise ValueError("Hartree point lies outside the radial work mesh")
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        right = torch.searchsorted(work_radius, radius.detach(), right=False)
        right = right.clamp(1, work_radius.numel() - 1)
        left = right - 1
        for degree in range(maximum_degree + 1):
            width = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            charge = (
                molecular_weight[:, selection]
                * deformation_density[:, selection]
            )[..., None] * harmonic
            if degree == 0:
                coordinate = radius
                mesh_coordinate = work_radius
            else:
                coordinate = radius.pow(degree)
                mesh_coordinate = work_radius.pow(degree)
            left_coordinate = mesh_coordinate[left]
            right_coordinate = mesh_coordinate[right]
            fraction = (coordinate - left_coordinate) / (
                right_coordinate - left_coordinate
            ).clamp_min(1.0e-30)
            left_fraction = 1.0 - fraction
            # The origin has zero r^2 volume.  The innermost learned point is
            # therefore assigned to the first positive radial node; its
            # contribution to all physical moments remains exact up to the
            # sub-grid origin interval.
            at_origin_interval = left == 0
            left_fraction = torch.where(
                at_origin_interval, torch.zeros_like(left_fraction), left_fraction
            )
            fraction = torch.where(
                at_origin_interval, torch.ones_like(fraction), fraction
            )
            block = output[:, atom, :, offset : offset + width]
            left_value = charge * left_fraction[..., None] / radial_volume[
                left
            ].clamp_min(1.0e-300)[..., None]
            right_value = charge * fraction[..., None] / radial_volume[
                right
            ].clamp_min(1.0e-300)[..., None]
            # ``scatter_add_`` retains the density and moving-node gradients;
            # only the integer radial topology is detached.
            block.scatter_add_(
                1,
                left[..., None].expand(-1, -1, width),
                left_value,
            )
            block.scatter_add_(
                1,
                right[..., None].expand(-1, -1, width),
                right_value,
            )
            offset += width
        offset = 0
    return output


def atom_centered_potential(
    points: torch.Tensor,
    positions: torch.Tensor,
    work_radius: torch.Tensor,
    localized_radial_potential: torch.Tensor,
    moments: torch.Tensor,
    *,
    maximum_degree: int,
    omega_bohr_inverse: float,
) -> torch.Tensor:
    """Assemble localized splines plus analytic screened multipoles."""

    batch, point_count = points.shape[:2]
    atoms = positions.shape[1]
    channels = (maximum_degree + 1) ** 2
    if localized_radial_potential.shape != (batch, atoms, work_radius.numel(), channels):
        raise ValueError("localized radial-potential shape is wrong")
    if moments.shape != (batch, atoms, channels):
        raise ValueError("multipole moment shape is wrong")
    result = points.new_zeros(batch, point_count)
    offset = 0
    for atom in range(atoms):
        displacement = points - positions[:, atom, None, :]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        local = _cubic_hermite_evaluate(
            work_radius,
            localized_radial_potential[:, atom],
            radius,
            outside_value=0.0,
        )
        offset = 0
        for degree in range(maximum_degree + 1):
            width = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            screened = screened_multipole_radial(
                radius, degree, omega_bohr_inverse
            )[..., None]
            radial = local[..., offset : offset + width] + (
                moments[:, atom, None, offset : offset + width] * screened
            )
            result = result + torch.sum(radial * harmonic, dim=-1)
            offset += width
    return result


def atom_centered_density(
    points: torch.Tensor,
    positions: torch.Tensor,
    work_radius: torch.Tensor,
    radial_density: torch.Tensor,
    *,
    maximum_degree: int,
) -> torch.Tensor:
    """Assemble reconstructed atom-centred density components at points."""

    batch, point_count = points.shape[:2]
    atoms = positions.shape[1]
    channels = (maximum_degree + 1) ** 2
    expected = (batch, atoms, work_radius.numel(), channels)
    if radial_density.shape != expected:
        raise ValueError(
            f"radial-density shape is {tuple(radial_density.shape)}, expected {expected}"
        )
    result = points.new_zeros(batch, point_count)
    for atom in range(atoms):
        displacement = points - positions[:, atom, None, :]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        direction = displacement / radius[..., None].clamp_min(1.0e-30)
        radial = _cubic_hermite_evaluate(
            work_radius,
            radial_density[:, atom],
            radius,
            outside_value=0.0,
        )
        offset = 0
        for degree in range(maximum_degree + 1):
            width = 2 * degree + 1
            harmonic = real_spherical_harmonics(degree, direction)
            result = result + torch.sum(
                radial[..., offset : offset + width] * harmonic,
                dim=-1,
            )
            offset += width
    return result


@dataclass(frozen=True)
class AimsHartreeEvaluation:
    potential: torch.Tensor
    energy: torch.Tensor
    deformation_density: torch.Tensor
    radial_density: torch.Tensor
    localized_radial_potential: torch.Tensor
    multipoles: torch.Tensor
    raw_deformation_charge: torch.Tensor
    compensated_deformation_charge: torch.Tensor


@dataclass(frozen=True)
class AimsHartreeFockEvaluation:
    """Variational AO representation of the discrete Hartree operator."""

    coulomb: torch.Tensor
    energy: torch.Tensor
    direct_coulomb: torch.Tensor
    adjoint_coulomb: torch.Tensor
    reference_coulomb: torch.Tensor
    reference_density_matrix: torch.Tensor


class FiniteAimsHartree(nn.Module):
    """Finite-molecule FHI-aims-style Hartree authority."""

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        free_atoms: FreeAtomReferenceBank,
        config: AimsHartreeConfig | None = None,
    ) -> None:
        super().__init__()
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        if numbers.ndim != 1:
            raise ValueError("atomic_numbers must be one dimensional")
        self.register_buffer("atomic_numbers", numbers)
        self.free_atoms = free_atoms
        self.config = config or AimsHartreeConfig()
        self.register_buffer(
            "work_radius",
            dense_radial_mesh(
                self.config.radial_work_points,
                self.config.radial_maximum_bohr,
                logarithmic_strength=self.config.radial_logarithmic_strength,
            ),
        )

    def forward(
        self,
        density: torch.Tensor,
        coordinates: torch.Tensor,
        positions: torch.Tensor,
        point_shells: torch.Tensor,
        shell_atoms: torch.Tensor,
        angular_weights: torch.Tensor,
        partition: torch.Tensor,
        integration_weights: torch.Tensor,
        electron_count: torch.Tensor | float,
        atomic_integration_weights: torch.Tensor | None = None,
    ) -> AimsHartreeEvaluation:
        if density.ndim != 2 or coordinates.shape[:2] != density.shape:
            raise ValueError("Hartree density/grid batch shapes do not agree")
        work_radius = self.work_radius.to(density)
        free_density = self.free_atoms.density(
            coordinates, positions, self.atomic_numbers
        ).to(density)
        deformation = density - free_density
        if atomic_integration_weights is None:
            shell_radius, shell_density = project_deformation_density(
                deformation,
                coordinates,
                positions,
                point_shells,
                shell_atoms,
                angular_weights,
                partition,
                maximum_degree=self.config.maximum_degree,
            )
            radial_density = reconstruct_radial_density(
                shell_radius,
                shell_density,
                shell_atoms,
                work_radius,
                atoms=self.atomic_numbers.numel(),
                maximum_degree=self.config.maximum_degree,
                width_factor=self.config.reconstruction_width_factor,
                ridge=self.config.reconstruction_ridge,
                taper_fraction=self.config.outer_taper_fraction,
                coordinate_scale_bohr=self.config.scattered_radial_scale_bohr,
            )
        else:
            if self.config.irregular_reconstruction == "spoke":
                radial_density = reconstruct_spoke_deformation_density(
                    deformation,
                    coordinates,
                    positions,
                    point_shells,
                    shell_atoms,
                    angular_weights,
                    partition,
                    work_radius,
                    maximum_degree=self.config.maximum_degree,
                    radial_scale_bohr=self.config.scattered_radial_scale_bohr,
                )
            elif self.config.irregular_reconstruction == "kernel":
                radial_density = kernel_deposit_deformation_density(
                    deformation,
                    coordinates,
                    positions,
                    point_shells,
                    shell_atoms,
                    atomic_integration_weights,
                    partition,
                    work_radius,
                    maximum_degree=self.config.maximum_degree,
                    width_factor=self.config.kernel_deposition_width_factor,
                )
            elif self.config.irregular_reconstruction == "deposit":
                radial_density = deposit_deformation_density(
                    deformation,
                    coordinates,
                    positions,
                    point_shells,
                    shell_atoms,
                    atomic_integration_weights,
                    partition,
                    work_radius,
                    maximum_degree=self.config.maximum_degree,
                )
            else:
                radial_density = reconstruct_scattered_deformation_density(
                    deformation,
                    coordinates,
                    positions,
                    point_shells,
                    shell_atoms,
                    atomic_integration_weights,
                    partition,
                    work_radius,
                    maximum_degree=self.config.maximum_degree,
                    ridge=self.config.scattered_reconstruction_ridge,
                    radial_scale_bohr=self.config.scattered_radial_scale_bohr,
                    taper_fraction=self.config.outer_taper_fraction,
                )
            target_moments = deformation_moments_from_grid(
                deformation,
                coordinates,
                positions,
                point_shells,
                shell_atoms,
                atomic_integration_weights,
                partition,
                maximum_degree=self.config.maximum_degree,
            )
            radial_density = _enforce_radial_moments(
                radial_density,
                work_radius,
                target_moments,
                maximum_degree=self.config.maximum_degree,
                width_bohr=self.config.compensation_width_bohr,
            )
        first = radial_hartree_solve(
            work_radius, radial_density, maximum_degree=self.config.maximum_degree
        )
        sqrt_four_pi = math.sqrt(4.0 * math.pi)
        raw_charge_by_atom = first.moments[..., 0] / sqrt_four_pi
        raw_charge = raw_charge_by_atom.sum(dim=-1)
        exact_total = torch.as_tensor(
            electron_count, dtype=density.dtype, device=density.device
        )
        if exact_total.ndim == 0:
            exact_total = exact_total.expand(density.shape[0])
        free_count_by_atom = self.free_atoms.electron_counts(
            self.atomic_numbers, density
        )
        exact_deformation = exact_total - free_count_by_atom.sum()
        correction = exact_deformation - raw_charge
        share = free_count_by_atom / free_count_by_atom.sum().clamp_min(1.0e-30)
        width = self.config.compensation_width_bohr
        alpha = 1.0 / width**2
        compensation = (
            (alpha / math.pi) ** 1.5
            * torch.exp(-alpha * work_radius.square())
            * sqrt_four_pi
        )
        radial_density = radial_density.clone()
        radial_density[..., 0] = radial_density[..., 0] + (
            correction[:, None, None]
            * share[None, :, None]
            * compensation[None, None, :]
        )
        solved = radial_hartree_solve(
            work_radius, radial_density, maximum_degree=self.config.maximum_degree
        )
        omega = 1.0 / self.config.ewald_radius_bohr
        degrees = _component_degrees(
            self.config.maximum_degree, device=density.device
        )
        screened = torch.stack(
            [
                screened_multipole_radial(work_radius, int(degree), omega)
                for degree in degrees.tolist()
            ],
            dim=-1,
        )
        localized = solved.full_potential - solved.moments[..., None, :] * screened[
            None, None
        ]
        total_moments = solved.moments.clone()
        # Add the exact spherical free-atom localized potential and monopole.
        for atom, number in enumerate(self.atomic_numbers.tolist()):
            table = self.free_atoms.tables[int(number)]
            free_potential = table.evaluate_potential(work_radius[None])[0].to(density)
            localized[:, atom, :, 0] = localized[:, atom, :, 0] + sqrt_four_pi * (
                free_potential - table.electron_count * screened[:, 0]
            )
            total_moments[:, atom, 0] = (
                total_moments[:, atom, 0] + sqrt_four_pi * table.electron_count
            )
        potential = atom_centered_potential(
            coordinates,
            positions,
            work_radius,
            localized,
            total_moments,
            maximum_degree=self.config.maximum_degree,
            omega_bohr_inverse=omega,
        )
        energy = 0.5 * torch.sum(integration_weights * density * potential, dim=-1)
        compensated_charge = total_moments[..., 0].sum(dim=-1) / sqrt_four_pi
        return AimsHartreeEvaluation(
            potential=potential,
            energy=energy,
            deformation_density=deformation,
            radial_density=radial_density,
            localized_radial_potential=localized,
            multipoles=total_moments,
            raw_deformation_charge=raw_charge,
            compensated_deformation_charge=compensated_charge,
        )


class FiniteAimsHartreeFock(nn.Module):
    """Promolecularly anchored self-adjoint AO Hartree operator.

    Radial reconstruction and point evaluation are separately convergent but
    are not exact weighted adjoints on a finite grid.  Symmetrizing the full
    map around zero density corrupts the large, accurately known free-atom
    field.  Instead, this wrapper preserves the direct promolecular field and
    applies ``(D + D^T) / 2`` only to the deformation response ``D`` around a
    supplied block-diagonal spherical free-atom AO density ``P_free``.

    Consequently the deformation kernel obeys

    ``Tr(dP1 dJ[dP2]) == Tr(dP2 dJ[dP1])``

    to floating-point precision, and the reported energy has the returned
    Coulomb matrix as its exact density-matrix derivative.  The pullback is
    expressed with composable PyTorch VJP operations here; a custom low-memory
    adjoint can replace it without changing the declared operator.
    """

    def __init__(self, solver: FiniteAimsHartree) -> None:
        super().__init__()
        self.solver = solver

    def variational_energy(
        self,
        density_matrix: torch.Tensor,
        ao_values: torch.Tensor,
        overlap: torch.Tensor,
        coordinates: torch.Tensor,
        positions: torch.Tensor,
        point_shells: torch.Tensor,
        shell_atoms: torch.Tensor,
        angular_weights: torch.Tensor,
        partition: torch.Tensor,
        integration_weights: torch.Tensor,
        atomic_integration_weights: torch.Tensor | None = None,
        reference_density_matrix: torch.Tensor | None = None,
        checkpoint_direct: bool = True,
        energy_mode: str = "variational",
    ) -> torch.Tensor:
        """Evaluate the anchored variational energy without an explicit VJP.

        For ``dP = P - P_free`` and the direct deformation response
        ``D[dP] = J_direct[P_free+dP] - J_direct[P_free]``, self-adjoint
        symmetrization does not alter the quadratic scalar:

        ``<dP, (D + D^T)dP/2> = <dP, D[dP]>``.

        This identity avoids retaining a generic AO-space VJP while taking a
        nuclear derivative.  Differentiating this scalar with respect to
        ``P`` still returns exactly the Coulomb matrix produced by
        :meth:`forward`.
        """

        if energy_mode not in {"variational", "direct"}:
            raise ValueError("energy_mode must be 'variational' or 'direct'")
        squeeze = density_matrix.ndim == 2
        if squeeze:
            density_matrix = density_matrix[None]
        if density_matrix.ndim != 3 or density_matrix.shape[-1] != density_matrix.shape[-2]:
            raise ValueError("density_matrix must have shape [batch,ao,ao]")
        batch, aos = density_matrix.shape[:2]
        if ao_values.ndim == 2:
            ao_values = ao_values[None].expand(batch, -1, -1)
        if overlap.ndim == 2:
            overlap = overlap[None].expand(batch, -1, -1)
        if coordinates.ndim == 2:
            coordinates = coordinates[None].expand(batch, -1, -1)
        if positions.ndim == 2:
            positions = positions[None].expand(batch, -1, -1)
        if angular_weights.ndim == 1:
            angular_weights = angular_weights[None].expand(batch, -1)
        if partition.ndim == 1:
            partition = partition[None].expand(batch, -1)
        if integration_weights.ndim == 1:
            integration_weights = integration_weights[None].expand(batch, -1)
        if atomic_integration_weights is not None and atomic_integration_weights.ndim == 1:
            atomic_integration_weights = atomic_integration_weights[None].expand(batch, -1)
        if reference_density_matrix is None:
            reference_density_matrix = torch.zeros_like(density_matrix)
        elif reference_density_matrix.ndim == 2:
            reference_density_matrix = reference_density_matrix[None].expand(
                batch, -1, -1
            )
        if reference_density_matrix.shape != density_matrix.shape:
            raise ValueError(
                "reference_density_matrix has shape "
                f"{tuple(reference_density_matrix.shape)}, expected "
                f"{tuple(density_matrix.shape)}"
            )
        for name, value, expected in (
            ("ao_values", ao_values, (batch, coordinates.shape[1], aos)),
            ("overlap", overlap, (batch, aos, aos)),
            ("integration_weights", integration_weights, (batch, coordinates.shape[1])),
        ):
            if value.shape != expected:
                raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {expected}")

        def direct_map(matrix: torch.Tensor) -> torch.Tensor:
            density = torch.einsum("bgm,bmn,bgn->bg", ao_values, matrix, ao_values)
            electron_count = torch.einsum("bij,bji->b", matrix, overlap)
            evaluation = self.solver(
                density,
                coordinates,
                positions,
                point_shells,
                shell_atoms,
                angular_weights,
                partition,
                integration_weights,
                electron_count,
                atomic_integration_weights=atomic_integration_weights,
            )
            weighted = integration_weights * evaluation.potential
            coulomb = torch.einsum("bgm,bg,bgn->bmn", ao_values, weighted, ao_values)
            return 0.5 * (coulomb + coulomb.mT)

        if checkpoint_direct and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            direct_coulomb = checkpoint(
                direct_map,
                density_matrix,
                use_reentrant=False,
                determinism_check="none",
            )
            reference_coulomb = (
                checkpoint(
                    direct_map,
                    reference_density_matrix,
                    use_reentrant=False,
                    determinism_check="none",
                )
                if energy_mode == "variational"
                else None
            )
        else:
            direct_coulomb = direct_map(density_matrix)
            reference_coulomb = (
                direct_map(reference_density_matrix)
                if energy_mode == "variational"
                else None
            )
        if energy_mode == "direct":
            energy = 0.5 * torch.einsum(
                "bij,bij->b", density_matrix, direct_coulomb
            )
            return energy[0] if squeeze else energy
        assert reference_coulomb is not None
        deformation = density_matrix - reference_density_matrix
        direct_deformation = direct_coulomb - reference_coulomb
        energy = (
            0.5
            * torch.einsum(
                "bij,bij->b", reference_density_matrix, reference_coulomb
            )
            + torch.einsum("bij,bij->b", deformation, reference_coulomb)
            + 0.5 * torch.einsum("bij,bij->b", deformation, direct_deformation)
        )
        return energy[0] if squeeze else energy

    def forward(
        self,
        density_matrix: torch.Tensor,
        ao_values: torch.Tensor,
        overlap: torch.Tensor,
        coordinates: torch.Tensor,
        positions: torch.Tensor,
        point_shells: torch.Tensor,
        shell_atoms: torch.Tensor,
        angular_weights: torch.Tensor,
        partition: torch.Tensor,
        integration_weights: torch.Tensor,
        atomic_integration_weights: torch.Tensor | None = None,
        reference_density_matrix: torch.Tensor | None = None,
    ) -> AimsHartreeFockEvaluation:
        squeeze = density_matrix.ndim == 2
        if squeeze:
            density_matrix = density_matrix[None]
        if density_matrix.ndim != 3 or density_matrix.shape[-1] != density_matrix.shape[-2]:
            raise ValueError("density_matrix must have shape [batch,ao,ao]")
        batch, aos = density_matrix.shape[:2]
        if ao_values.ndim == 2:
            ao_values = ao_values[None].expand(batch, -1, -1)
        if overlap.ndim == 2:
            overlap = overlap[None].expand(batch, -1, -1)
        if coordinates.ndim == 2:
            coordinates = coordinates[None].expand(batch, -1, -1)
        if positions.ndim == 2:
            positions = positions[None].expand(batch, -1, -1)
        if angular_weights.ndim == 1:
            angular_weights = angular_weights[None].expand(batch, -1)
        if partition.ndim == 1:
            partition = partition[None].expand(batch, -1)
        if integration_weights.ndim == 1:
            integration_weights = integration_weights[None].expand(batch, -1)
        if reference_density_matrix is None:
            reference_density_matrix = torch.zeros_like(density_matrix)
        elif reference_density_matrix.ndim == 2:
            reference_density_matrix = reference_density_matrix[None].expand(
                batch, -1, -1
            )
        if reference_density_matrix.shape != density_matrix.shape:
            raise ValueError(
                "reference_density_matrix has shape "
                f"{tuple(reference_density_matrix.shape)}, expected "
                f"{tuple(density_matrix.shape)}"
            )
        if atomic_integration_weights is not None and atomic_integration_weights.ndim == 1:
            atomic_integration_weights = atomic_integration_weights[None].expand(batch, -1)
        for name, value, expected in (
            ("ao_values", ao_values, (batch, coordinates.shape[1], aos)),
            ("overlap", overlap, (batch, aos, aos)),
            ("integration_weights", integration_weights, (batch, coordinates.shape[1])),
        ):
            if value.shape != expected:
                raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {expected}")

        def direct_map(matrix: torch.Tensor) -> torch.Tensor:
            density = torch.einsum("bgm,bmn,bgn->bg", ao_values, matrix, ao_values)
            electron_count = torch.einsum("bij,bji->b", matrix, overlap)
            evaluation = self.solver(
                density,
                coordinates,
                positions,
                point_shells,
                shell_atoms,
                angular_weights,
                partition,
                integration_weights,
                electron_count,
                atomic_integration_weights=atomic_integration_weights,
            )
            weighted = integration_weights * evaluation.potential
            coulomb = torch.einsum("bgm,bg,bgn->bmn", ao_values, weighted, ao_values)
            return 0.5 * (coulomb + coulomb.mT)

        reference_coulomb = direct_map(reference_density_matrix)
        deformation = density_matrix - reference_density_matrix

        def deformation_map(delta: torch.Tensor) -> torch.Tensor:
            return direct_map(reference_density_matrix + delta) - reference_coulomb

        direct_deformation, pullback = torch.func.vjp(deformation_map, deformation)
        (adjoint_deformation,) = pullback(deformation)
        adjoint_deformation = 0.5 * (
            adjoint_deformation + adjoint_deformation.mT
        )
        symmetric_deformation = 0.5 * (
            direct_deformation + adjoint_deformation
        )
        coulomb = reference_coulomb + symmetric_deformation
        direct_coulomb = reference_coulomb + direct_deformation
        adjoint_coulomb = reference_coulomb + adjoint_deformation
        reference_energy = 0.5 * torch.einsum(
            "bij,bij->b", reference_density_matrix, reference_coulomb
        )
        linear_energy = torch.einsum(
            "bij,bij->b", deformation, reference_coulomb
        )
        deformation_energy = 0.5 * torch.einsum(
            "bij,bij->b", deformation, symmetric_deformation
        )
        energy = reference_energy + linear_energy + deformation_energy
        if squeeze:
            return AimsHartreeFockEvaluation(
                coulomb=coulomb[0],
                energy=energy[0],
                direct_coulomb=direct_coulomb[0],
                adjoint_coulomb=adjoint_coulomb[0],
                reference_coulomb=reference_coulomb[0],
                reference_density_matrix=reference_density_matrix[0],
            )
        return AimsHartreeFockEvaluation(
            coulomb=coulomb,
            energy=energy,
            direct_coulomb=direct_coulomb,
            adjoint_coulomb=adjoint_coulomb,
            reference_coulomb=reference_coulomb,
            reference_density_matrix=reference_density_matrix,
        )
