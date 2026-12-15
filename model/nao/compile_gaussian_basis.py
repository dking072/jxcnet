"""Compile libcint-normalized Gaussian contractions into radial tables."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from model.nao.basis_manifest import NAOBasisManifest
from model.nao.radial_spline import (
    QuinticRadialTable,
    quintic_coefficients,
)


@dataclass
class CompiledNAOBasis:
    """Tables aligned one-for-one with ``model.grids.ao.BasisData.shells``."""

    gaussian_basis: object
    tables: list[QuinticRadialTable]
    manifest: NAOBasisManifest | None
    spacing: float
    maximum_radius: float
    tail_tolerance: float
    # Persistent same-shape packs used by the hot evaluator.  Building these
    # once avoids a device-to-device ``torch.stack`` for every AO evaluation.
    group_indices: tuple[tuple[int, ...], ...]
    group_atoms: tuple[torch.Tensor, ...]
    group_tables: tuple[torch.Tensor, ...]
    group_unique_tables: tuple[torch.Tensor, ...]
    group_table_ids: tuple[torch.Tensor, ...]
    compact_only: bool = False

    @property
    def nao(self) -> int:
        return int(self.gaussian_basis.nao)

    @property
    def ao_atom(self) -> torch.Tensor:
        return self.gaussian_basis.ao_atom

    def to(self, *, device=None, dtype=None) -> "CompiledNAOBasis":
        tables = [
            QuinticRadialTable(
                coefficients=value.coefficients.to(device=device, dtype=dtype),
                spacing=value.spacing,
                maximum_radius=value.maximum_radius,
            )
            for value in self.tables
        ]
        return CompiledNAOBasis(
            gaussian_basis=self.gaussian_basis,
            tables=tables,
            manifest=self.manifest,
            spacing=self.spacing,
            maximum_radius=self.maximum_radius,
            tail_tolerance=self.tail_tolerance,
            group_indices=self.group_indices,
            group_atoms=tuple(value.to(device=device) for value in self.group_atoms),
            group_tables=tuple(
                value.to(device=device, dtype=dtype) for value in self.group_tables
            ),
            group_unique_tables=tuple(
                value.to(device=device, dtype=dtype)
                for value in self.group_unique_tables
            ),
            group_table_ids=tuple(
                value.to(device=device) for value in self.group_table_ids
            ),
            compact_only=self.compact_only,
        )


def _radial_derivatives(
    radius: torch.Tensor,
    exponents: torch.Tensor,
    coefficients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exponential = torch.exp(-radius[:, None] ** 2 * exponents[None])
    weighted = exponential[:, :, None] * coefficients[None]
    value = weighted.sum(dim=1)
    first = (-2.0 * radius[:, None, None] * exponents[None, :, None] * weighted).sum(
        dim=1
    )
    second = (
        (
            4.0 * exponents[None, :, None].square() * radius[:, None, None].square()
            - 2.0 * exponents[None, :, None]
        )
        * weighted
    ).sum(dim=1)
    return value, first, second


def compile_gaussian_basis(
    basis,
    *,
    spacing: float = 0.002,
    maximum_radius: float | None = None,
    tail_tolerance: float = 1.0e-15,
    manifest: NAOBasisManifest | None = None,
    compact_only: bool = False,
) -> CompiledNAOBasis:
    """Compile a Torch Gaussian ``BasisData`` without changing AO ordering."""

    if spacing <= 0.0:
        raise ValueError("radial spacing must be positive")
    if not 0.0 < tail_tolerance < 1.0:
        raise ValueError("tail tolerance must lie in (0,1)")
    if not basis.shells:
        raise ValueError("cannot compile an empty basis")
    minimum_exponent = min(float(shell.exps.min()) for shell in basis.shells)
    inferred = math.sqrt(-math.log(tail_tolerance) / minimum_exponent)
    rmax = float(maximum_radius if maximum_radius is not None else inferred)
    intervals = int(math.ceil(rmax / spacing))
    rmax = intervals * float(spacing)
    tables = []
    for shell in basis.shells:
        radius = torch.arange(
            intervals + 1,
            dtype=shell.exps.dtype,
            device=shell.exps.device,
        ) * float(spacing)
        value, first, second = _radial_derivatives(
            radius, shell.exps, shell.coeffs
        )
        coefficients = quintic_coefficients(
            value[:-1],
            first[:-1],
            second[:-1],
            value[1:],
            first[1:],
            second[1:],
            spacing,
        )
        tables.append(
            QuinticRadialTable(
                coefficients=coefficients,
                spacing=float(spacing),
                maximum_radius=rmax,
            )
        )
    from model.grids.ao import _shell_shape_groups

    group_indices = tuple(
        tuple(index for index, _ in group)
        for group in _shell_shape_groups(basis)
    )
    group_tables = tuple(
        torch.stack([tables[index].coefficients for index in indices])
        for indices in group_indices
    )
    unique_table_groups = []
    table_id_groups = []
    for indices in group_indices:
        unique: list[torch.Tensor] = []
        ids = []
        for index in indices:
            candidate = tables[index].coefficients
            match = next(
                (
                    unique_index
                    for unique_index, value in enumerate(unique)
                    if torch.equal(candidate, value)
                ),
                None,
            )
            if match is None:
                match = len(unique)
                unique.append(candidate)
            ids.append(match)
        unique_table_groups.append(torch.stack(unique))
        table_id_groups.append(
            torch.tensor(ids, dtype=torch.long, device=unique[0].device)
        )
    return CompiledNAOBasis(
        gaussian_basis=basis,
        tables=[] if compact_only else tables,
        manifest=manifest,
        spacing=float(spacing),
        maximum_radius=rmax,
        tail_tolerance=float(tail_tolerance),
        group_indices=group_indices,
        group_atoms=tuple(
            torch.tensor(
                [basis.shells[index].ia for index in indices],
                dtype=torch.long,
                device=basis.ao_atom.device,
            )
            for indices in group_indices
        ),
        group_tables=() if compact_only else group_tables,
        group_unique_tables=tuple(unique_table_groups),
        group_table_ids=tuple(table_id_groups),
        compact_only=bool(compact_only),
    )
