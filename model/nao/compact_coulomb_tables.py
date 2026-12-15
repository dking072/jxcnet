"""Numerical two-centre Coulomb tables for compact radial auxiliaries."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import itertools
import math
from typing import Literal

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.special import roots_legendre, spherical_jn

from model.nao.multipole_auxiliary import (
    CompactMultipoleBasis,
    CompactMultipoleShell,
    _interpolate,
)
from model.nao.compact_fourier_metric import (
    _radial_fourier_bessel,
    gram_body_frame_pair_block,
)
from model.nao.compensation import GaussianCompensationModel
from model.nao.compensation_metric import SparseMetricCorrection
from model.nao.solid_harmonics import real_spherical_harmonics
from model.nao.solid_harmonics import (
    contracted_spherical_rotation,
    rotation_z_to_vector,
)


def _offline_angular_grid(points: int):
    """Lebedev authority used only while compiling immutable radial tables."""

    from pyscf.dft.gen_grid import MakeAngularGrid

    return MakeAngularGrid(points)


_SPARSE_LOCAL_TOPOLOGY_CACHE = OrderedDict()
_SPARSE_LOCAL_TOPOLOGY_CACHE_LIMIT = 16
_HETEROGENEOUS_TABLE_TENSOR_CACHE = {}


EwaldPart = Literal["full", "short", "long"]


def _ewald_reciprocal_partition(
    wave_number: torch.Tensor,
    *,
    ewald_radius: float | None,
    part: EwaldPart,
) -> torch.Tensor:
    """Return the nonnegative reciprocal multiplier for an Ewald split.

    The real-space convention is

    ``1/r = erfc(r/r0)/r + erf(r/r0)/r``.

    Consequently the long-range multiplier is
    ``exp(-(k*r0/2)**2)`` and the short-range multiplier is its complement.
    Keeping this factor separate from the compact radial transforms makes the
    identity ``short + long == full`` exact up to floating-point summation.
    """

    if part not in ("full", "short", "long"):
        raise ValueError(f"unknown Ewald partition {part!r}")
    if part == "full":
        if ewald_radius is not None and ewald_radius <= 0.0:
            raise ValueError("Ewald radius must be positive")
        return torch.ones_like(wave_number)
    if ewald_radius is None or ewald_radius <= 0.0:
        raise ValueError("short/long Ewald partitions require a positive radius")
    long_range = torch.exp(
        -0.25 * float(ewald_radius) ** 2 * wave_number.square()
    )
    if part == "long":
        return long_range
    # expm1 retains the small-k short-range weight much more accurately than
    # subtracting two nearly equal FP64 values.
    return -torch.expm1(
        -0.25 * float(ewald_radius) ** 2 * wave_number.square()
    )


@dataclass(frozen=True)
class CompactCoulombPairTable:
    angular_i: int
    angular_j: int
    radial_i: int
    radial_j: int
    spacing: float
    maximum_radius: float
    coefficients: torch.Tensor


@dataclass(frozen=True)
class CompactCoulombTablePackage:
    tables: dict[tuple[int, int], CompactCoulombPairTable]
    shell_type: tuple[int, ...]
    type_fingerprint: tuple[str, ...]

    def lookup(self, type_i: int, type_j: int) -> tuple[CompactCoulombPairTable, bool]:
        if type_i <= type_j:
            return self.tables[(type_i, type_j)], False
        return self.tables[(type_j, type_i)], True


@dataclass(frozen=True)
class ContractedLocalMetricForce:
    """Contracted local metric energy/force without a retained dense graph."""

    energy: torch.Tensor
    force: torch.Tensor


def bind_compact_coulomb_package(
    package: CompactCoulombTablePackage,
    basis,
    atomic_numbers: torch.Tensor,
) -> CompactCoulombTablePackage:
    """Bind canonical fingerprints to a runtime shell order.

    ``shell_type`` in a serialized package describes the molecule used to
    generate it and is not portable across atom permutations.  Fingerprints
    are the canonical authority; this function rebuilds only the positional
    shell assignment for the runtime basis.
    """

    _representatives, runtime_shell_type, runtime_fingerprints = (
        canonical_compact_shell_types(basis, atomic_numbers)
    )
    representative_type = []
    structural_package_types: dict[tuple[int, int, int], list[int]] = {}
    for type_index, fingerprint in enumerate(package.type_fingerprint):
        element = int(fingerprint.split(":", 1)[0].split("=", 1)[1])
        diagonal = package.tables[(type_index, type_index)]
        key = (element, diagonal.angular_i, diagonal.radial_i)
        structural_package_types.setdefault(key, []).append(type_index)
    structural_runtime_counts: dict[tuple[int, int, int], int] = {}
    for representative, fingerprint in zip(
        _representatives, runtime_fingerprints, strict=True
    ):
        element = int(fingerprint.split(":", 1)[0].split("=", 1)[1])
        key = (
            element,
            representative.angular,
            representative.radial_channels,
        )
        ordinal = structural_runtime_counts.get(key, 0)
        structural_runtime_counts[key] = ordinal + 1
        candidates = structural_package_types.get(key, ())
        if ordinal >= len(candidates):
            raise ValueError(
                "canonical Coulomb package lacks runtime shell type "
                f"{key} ordinal {ordinal}"
            )
        representative_type.append(candidates[ordinal])
    return CompactCoulombTablePackage(
        tables=package.tables,
        shell_type=tuple(
            representative_type[index] for index in runtime_shell_type
        ),
        type_fingerprint=package.type_fingerprint,
    )


def canonical_compact_shell_types(
    basis,
    atomic_numbers: torch.Tensor,
) -> tuple[tuple[CompactMultipoleShell, ...], tuple[int, ...], tuple[str, ...]]:
    """Return canonical element/shell representatives and runtime type IDs."""

    type_lookup = {}
    representatives = []
    shell_type = []
    fingerprints = []
    for shell in basis.shells:
        fingerprint = (
            int(atomic_numbers[shell.atom]),
            _shell_fingerprint(shell),
        )
        if fingerprint not in type_lookup:
            type_lookup[fingerprint] = len(representatives)
            representatives.append(shell)
            fingerprints.append(f"Z={fingerprint[0]}:{fingerprint[1]}")
        shell_type.append(type_lookup[fingerprint])
    return (
        tuple(representatives),
        tuple(shell_type),
        tuple(fingerprints),
    )


def compact_coulomb_package_state(
    package: CompactCoulombTablePackage,
) -> dict:
    """Convert a table package to a tensor-only checkpoint state."""

    return {
        "shell_type": package.shell_type,
        "type_fingerprint": package.type_fingerprint,
        "tables": {
            key: {
                "angular_i": table.angular_i,
                "angular_j": table.angular_j,
                "radial_i": table.radial_i,
                "radial_j": table.radial_j,
                "spacing": table.spacing,
                "maximum_radius": table.maximum_radius,
                "coefficients": table.coefficients,
            }
            for key, table in package.tables.items()
        },
    }


def compact_coulomb_package_from_state(state: dict) -> CompactCoulombTablePackage:
    """Restore a tensor-only canonical table checkpoint."""

    return CompactCoulombTablePackage(
        tables={
            tuple(key): CompactCoulombPairTable(**value)
            for key, value in state["tables"].items()
        },
        shell_type=tuple(state["shell_type"]),
        type_fingerprint=tuple(state["type_fingerprint"]),
    )


def _shell_fingerprint(shell: CompactMultipoleShell) -> str:
    digest = hashlib.sha1()
    digest.update(str(shell.angular).encode())
    digest.update(str(shell.spacing).encode())
    digest.update(str(shell.cutoff).encode())
    for tensor in (
        shell.density_coefficients,
        shell.total_coefficients,
        shell.moments,
    ):
        if tensor is None:
            raise ValueError("compact shell is missing table data")
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def generate_local_correction_table_package(
    basis,
    atomic_numbers: torch.Tensor,
    model: GaussianCompensationModel,
    *,
    spacing: float = 0.02,
    angular_points: int = 302,
    method: str = "translated-density",
    maximum_wave_number: float = 80.0,
    wave_points: int = 512,
    fourier_tail_fraction: float = 0.6,
) -> CompactCoulombTablePackage:
    """Generate one canonical table per element/radial-shell type pair."""

    representatives, shell_type, fingerprints = canonical_compact_shell_types(
        basis, atomic_numbers
    )
    tables = {}
    for type_i, shell_i in enumerate(representatives):
        for type_j in range(type_i, len(representatives)):
            tables[(type_i, type_j)] = generate_local_correction_pair_table(
                shell_i,
                representatives[type_j],
                model,
                spacing=spacing,
                angular_points=angular_points,
                method=method,
                maximum_wave_number=maximum_wave_number,
                wave_points=wave_points,
                fourier_tail_fraction=fourier_tail_fraction,
            )
    return CompactCoulombTablePackage(
        tables=tables,
        shell_type=tuple(shell_type),
        type_fingerprint=tuple(fingerprints),
    )


def generate_ewald_short_range_table_package(
    basis: CompactMultipoleBasis,
    atomic_numbers: torch.Tensor,
    *,
    ewald_radius: float,
    spacing: float = 0.05,
    maximum_radius: float | None = None,
    tail_extent: float = 6.0,
    tail_tolerance: float = 1.0e-10,
    enforce_zero_tail: bool = True,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
) -> CompactCoulombTablePackage:
    """Generate transferable screened-Coulomb tables by shell type."""

    representatives, shell_type, fingerprints = canonical_compact_shell_types(
        basis, atomic_numbers
    )
    tables = {}
    for type_i, shell_i in enumerate(representatives):
        for type_j in range(type_i, len(representatives)):
            table, _reports = generate_ewald_short_range_pair_table(
                shell_i,
                representatives[type_j],
                ewald_radius=ewald_radius,
                spacing=spacing,
                maximum_radius=maximum_radius,
                tail_extent=tail_extent,
                tail_tolerance=tail_tolerance,
                enforce_zero_tail=enforce_zero_tail,
                maximum_wave_numbers=maximum_wave_numbers,
                segment_width=segment_width,
                segment_order=segment_order,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
            tables[(type_i, type_j)] = table
    return CompactCoulombTablePackage(
        tables=tables,
        shell_type=tuple(shell_type),
        type_fingerprint=tuple(
            f"{fingerprint}:ewald-short-r0={float(ewald_radius):.12g}"
            for fingerprint in fingerprints
        ),
    )


def _cubic_coefficients(radius, values):
    spline = CubicSpline(radius, values, axis=0)
    spacing = float(radius[1] - radius[0])
    return np.stack(
        (
            spline.c[3],
            spline.c[2] * spacing,
            spline.c[1] * spacing**2,
            spline.c[0] * spacing**3,
        ),
        axis=-1,
    )


def _hermite_coefficients(radius, values, derivatives):
    """Pack a value-and-derivative body-frame oracle into runtime cubics."""

    spline = CubicHermiteSpline(radius, values, derivatives, axis=0)
    spacing = float(radius[1] - radius[0])
    return np.stack(
        (
            spline.c[3],
            spline.c[2] * spacing,
            spline.c[1] * spacing**2,
            spline.c[0] * spacing**3,
        ),
        axis=-1,
    )


def generate_gram_body_frame_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    spacing: float = 0.05,
    maximum_radius: float | None = None,
    cell_length: float = 40.0,
    reciprocal_shape: tuple[int, int, int] = (96, 96, 96),
) -> CompactCoulombPairTable:
    """Generate a full ``(m,m')`` table directly from the Gram authority.

    This deliberately stores the uncompressed body-frame block.  It is an
    offline correctness route: coupled-angular compression is only allowed
    after these blocks pass assembled-system spectral gates.
    """

    if spacing <= 0.0:
        raise ValueError("table spacing must be positive")
    if maximum_radius is None:
        if model is None:
            maximum_radius = shell_i.cutoff + shell_j.cutoff
        else:
            # The local operator is compact minus compensation.  It vanishes
            # only after both the compact auxiliary and its finite tabulated
            # compensation density cease to overlap the other center.
            # Using only the compact-shell radii silently truncates the
            # compensation-overlap correction for tight shells.
            maximum_radius = max(
                shell_i.cutoff,
                model.channel(shell_i.angular).cutoff,
            ) + max(
                shell_j.cutoff,
                model.channel(shell_j.angular).cutoff,
            )
    intervals = int(np.ceil(maximum_radius / spacing))
    radius = np.arange(intervals + 1, dtype=np.float64) * spacing
    values = []
    derivatives = []
    for separation in radius:
        value, derivative = gram_body_frame_pair_block(
            shell_i,
            shell_j,
            torch.tensor(separation, dtype=torch.float64),
            cell_length=cell_length,
            reciprocal_shape=reciprocal_shape,
        )
        values.append(value.cpu().numpy())
        derivatives.append(derivative.cpu().numpy())
    coefficients = _hermite_coefficients(
        radius,
        np.stack(values),
        np.stack(derivatives),
    )
    return CompactCoulombPairTable(
        angular_i=shell_i.angular,
        angular_j=shell_j.angular,
        radial_i=shell_i.radial_channels,
        radial_j=shell_j.radial_channels,
        spacing=spacing,
        maximum_radius=float(radius[-1]),
        coefficients=torch.from_numpy(coefficients),
    )


def certify_gram_body_frame_pair_table(
    table: CompactCoulombPairTable,
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    separations: torch.Tensor,
    *,
    cell_length: float = 40.0,
    reciprocal_shape: tuple[int, int, int] = (96, 96, 96),
) -> dict[str, float]:
    """Certify interpolation using adversarial block singular directions."""

    maximum_operator_error = 0.0
    maximum_relative_operator_error = 0.0
    maximum_derivative_operator_error = 0.0
    for separation in separations:
        displacement = separation.new_tensor([0.0, 0.0, float(separation)])
        block, derivative = evaluate_compact_coulomb_pair_table(
            table, displacement
        )
        reference, reference_derivative = gram_body_frame_pair_block(
            shell_i,
            shell_j,
            separation,
            cell_length=cell_length,
            reciprocal_shape=reciprocal_shape,
        )
        block_error = float(torch.linalg.matrix_norm(block - reference, ord=2))
        reference_norm = float(torch.linalg.matrix_norm(reference, ord=2))
        derivative_error = float(
            torch.linalg.matrix_norm(
                derivative - reference_derivative, ord=2
            )
        )
        maximum_operator_error = max(maximum_operator_error, block_error)
        maximum_relative_operator_error = max(
            maximum_relative_operator_error,
            block_error / max(reference_norm, torch.finfo(torch.float64).tiny),
        )
        maximum_derivative_operator_error = max(
            maximum_derivative_operator_error, derivative_error
        )
    return {
        "maximum_operator_error": maximum_operator_error,
        "maximum_relative_operator_error": maximum_relative_operator_error,
        "maximum_derivative_operator_error": (
            maximum_derivative_operator_error
        ),
    }


def compact_coulomb_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    separations: torch.Tensor,
    *,
    angular_points: int = 302,
) -> torch.Tensor:
    """Integrate ``xi_i * v[xi_j]`` for canonical z separations."""

    if shell_i.density_coefficients is None:
        raise ValueError("left compact shell lacks radial density tables")
    angular_grid = torch.as_tensor(
        _offline_angular_grid(angular_points),
        dtype=separations.dtype,
        device=separations.device,
    )
    directions = angular_grid[:, :3]
    angular_weights = angular_grid[:, 3] * (4.0 * torch.pi)
    intervals = shell_i.density_coefficients.shape[0]
    radius = (
        torch.arange(
            intervals + 1,
            dtype=separations.dtype,
            device=separations.device,
        )
        * shell_i.spacing
    )
    density_radial = _interpolate(
        shell_i.density_coefficients,
        radius,
        shell_i.spacing,
    )
    radial_weights = torch.ones_like(radius) * shell_i.spacing
    radial_weights[[0, -1]] *= 0.5
    points = (radius[:, None, None] * directions[None, :, :]).reshape(-1, 3)
    weights = (
        radial_weights[:, None] * radius[:, None].square() * angular_weights[None, :]
    ).reshape(-1)
    left_harmonics = real_spherical_harmonics(shell_i.angular, points)
    left_radial = (
        density_radial[:, None, :]
        .expand(-1, len(directions), -1)
        .reshape(len(points), shell_i.radial_channels)
    )
    left = torch.einsum("pa,pm->pam", left_radial, left_harmonics)
    blocks = []
    for separation in separations:
        zero = torch.zeros((), dtype=points.dtype, device=points.device)
        axial_displacement = torch.stack((zero, zero, separation))
        displacement = points - axial_displacement
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        right_radial = _interpolate(
            shell_j.total_coefficients,
            distance,
            shell_j.spacing,
        )
        right_radial = torch.where(
            (distance < shell_j.cutoff)[:, None],
            right_radial,
            distance.clamp_min(1e-30).pow(-(shell_j.angular + 1))[:, None] * shell_j.moments,
        )
        right_harmonics = real_spherical_harmonics(shell_j.angular, displacement)
        right = torch.einsum("pb,pn->pbn", right_radial, right_harmonics)
        block = torch.einsum("p,pam,pbn->ambn", weights, left, right).reshape(
            shell_i.radial_channels * shell_i.angular_channels,
            shell_j.radial_channels * shell_j.angular_channels,
        )
        blocks.append(block)
    return torch.stack(blocks)


def _compensation_shell(
    model: GaussianCompensationModel,
    angular: int,
) -> CompactMultipoleShell:
    channel = model.channel(angular)
    zeros = torch.zeros_like(channel.potential_coefficients)
    return CompactMultipoleShell(
        atom=0,
        angular=angular,
        spacing=channel.spacing,
        cutoff=channel.cutoff,
        total_coefficients=channel.potential_coefficients[:, None],
        near_coefficients=zeros[:, None],
        moments=channel.self_metric.new_ones(1),
        auxiliary_start=0,
        density_coefficients=channel.density_coefficients[:, None],
    )


def compact_local_correction_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    model: GaussianCompensationModel,
    separations: torch.Tensor,
    *,
    angular_points: int = 302,
) -> torch.Tensor:
    """Compact-minus-compensation metric blocks in one quadrature."""

    compact = compact_coulomb_blocks(
        shell_i,
        shell_j,
        separations,
        angular_points=angular_points,
    )
    unit = compact_coulomb_blocks(
        _compensation_shell(model, shell_i.angular),
        _compensation_shell(model, shell_j.angular),
        separations,
        angular_points=angular_points,
    )
    expanded = torch.einsum(
        "a,b,smn->sambn",
        shell_i.moments,
        shell_j.moments,
        unit,
    ).reshape_as(compact)
    return compact - expanded


def fourier_bessel_local_correction_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    model: GaussianCompensationModel,
    separations: torch.Tensor,
    *,
    maximum_wave_number: float = 80.0,
    wave_points: int = 512,
    fourier_tail_fraction: float = 0.6,
    angular_points: int = 590,
    separation_chunk_size: int = 16,
) -> torch.Tensor:
    """Residual-density local metric from direct Fourier--Bessel transforms.

    The small residual radial functions are formed before any Coulomb
    contraction.  This avoids subtracting two completed pair energies.
    """

    nodes, weights = roots_legendre(wave_points)
    wave_number = torch.as_tensor(
        0.5 * maximum_wave_number * (nodes + 1.0),
        dtype=separations.dtype,
        device=separations.device,
    )
    wave_weight = torch.as_tensor(
        0.5 * maximum_wave_number * weights,
        dtype=separations.dtype,
        device=separations.device,
    )
    compact_i = _radial_fourier_bessel(shell_i, wave_number)
    compact_j = _radial_fourier_bessel(shell_j, wave_number)
    compensation_i_shell = _compensation_shell(model, shell_i.angular)
    compensation_j_shell = _compensation_shell(model, shell_j.angular)
    compensation_i = _radial_fourier_bessel(
        compensation_i_shell, wave_number
    )[:, 0]
    compensation_j = _radial_fourier_bessel(
        compensation_j_shell, wave_number
    )[:, 0]
    global_i = compensation_i[:, None] * shell_i.moments[None]
    global_j = compensation_j[:, None] * shell_j.moments[None]
    residual_i = compact_i - global_i
    residual_j = compact_j - global_j
    radial_local = (
        torch.einsum("ka,kb->kab", residual_i, residual_j)
        + torch.einsum("ka,kb->kab", residual_i, global_j)
        + torch.einsum("ka,kb->kab", global_i, residual_j)
    )

    angular_grid = torch.as_tensor(
        _offline_angular_grid(angular_points),
        dtype=separations.dtype,
        device=separations.device,
    )
    direction = angular_grid[:, :3]
    angular_weight = angular_grid[:, 3] * (4.0 * torch.pi)
    harmonics_i = real_spherical_harmonics(shell_i.angular, direction)
    harmonics_j = real_spherical_harmonics(shell_j.angular, direction)
    angular_phase = ((-1j) ** shell_i.angular) * (
        (1j) ** shell_j.angular
    )
    blocks = []
    for start in range(0, len(separations), separation_chunk_size):
        current = separations[start : start + separation_chunk_size]
        phase = torch.exp(
            1j
            * torch.einsum(
                "k,r,p->rkp",
                wave_number,
                current,
                direction[:, 2],
            )
        )
        angular_kernel = torch.einsum(
            "p,pm,pn,rkp->rkmn",
            angular_weight.to(phase.dtype),
            harmonics_i.to(phase.dtype),
            harmonics_j.to(phase.dtype),
            phase,
        )
        blocks.append(
            8.0
            * torch.real(
                angular_phase
                * torch.einsum(
                    "k,kab,rkmn->rambn",
                    wave_weight.to(angular_kernel.dtype),
                    radial_local.to(angular_kernel.dtype),
                    angular_kernel,
                )
            )
        )
    return torch.cat(blocks).reshape(
        len(separations),
        shell_i.radial_channels * shell_i.angular_channels,
        shell_j.radial_channels * shell_j.angular_channels,
    )


def gaussian_reciprocal_filter_defect_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    model: GaussianCompensationModel,
    separations: torch.Tensor,
    *,
    filter_start: float = 10.0,
    filter_stop: float = 20.0,
    maximum_exponent: float = 48.0,
    wave_points: int = 256,
    separation_chunk_size: int = 32,
) -> torch.Tensor:
    """Continuous high-frequency defect removed by the free-space mesh.

    The filtered mesh represents the Gaussian compensation metric multiplied
    by ``1-smoothstep(z)`` in reciprocal space, where

    ``z = sigma**2 * |k|**2``

    for the two-density metric.  This routine tabulates the complementary
    short-range operator.  Its angular integral is reduced analytically to a
    finite real-spherical coupling and only the one-dimensional radial
    Fourier--Bessel integral is quadrature evaluated.
    """

    if not 0.0 < filter_start < filter_stop < maximum_exponent:
        raise ValueError(
            "filter limits must satisfy 0 < start < stop < maximum exponent"
        )
    if wave_points < 16 or separation_chunk_size <= 0:
        raise ValueError("invalid Gaussian filter-defect quadrature controls")
    if shell_i.radial_channels != 1 or shell_j.radial_channels != 1:
        raise ValueError("Gaussian filter defect expects one radial channel")
    nodes, weights = roots_legendre(wave_points)
    maximum_wave_number = math.sqrt(maximum_exponent) / model.sigma
    wave_number = torch.as_tensor(
        0.5 * maximum_wave_number * (nodes + 1.0),
        dtype=separations.dtype,
        device=separations.device,
    )
    wave_weight = torch.as_tensor(
        0.5 * maximum_wave_number * weights,
        dtype=separations.dtype,
        device=separations.device,
    )
    radial_i = _radial_fourier_bessel(shell_i, wave_number)[:, 0]
    radial_j = _radial_fourier_bessel(shell_j, wave_number)[:, 0]
    exponent = model.sigma**2 * wave_number.square()
    coordinate = (
        (exponent - filter_start) / (filter_stop - filter_start)
    ).clamp(0.0, 1.0)
    highpass = coordinate.pow(3) * (
        coordinate * (6.0 * coordinate - 15.0) + 10.0
    )
    radial = radial_i * radial_j * highpass
    orders, angular = _body_frame_angular_coupling(
        shell_i.angular,
        shell_j.angular,
        dtype=separations.dtype,
        device=separations.device,
    )
    phase = ((-1j) ** shell_i.angular) * ((1j) ** shell_j.angular)
    blocks = []
    for start in range(0, len(separations), separation_chunk_size):
        current = separations[start : start + separation_chunk_size]
        argument = (
            current[:, None] * wave_number[None]
        ).detach().cpu().numpy()
        bessel = torch.as_tensor(
            np.stack(
                [spherical_jn(order, argument) for order in orders],
                axis=0,
            ),
            dtype=separations.dtype,
            device=separations.device,
        )
        angular_value = torch.einsum(
            "lmn,lrk->rkmn", angular, bessel.to(angular.dtype)
        )
        block = 8.0 * torch.real(
            phase
            * torch.einsum(
                "k,k,rkmn->rmn",
                wave_weight.to(angular.dtype),
                radial.to(angular.dtype),
                angular_value,
            )
        )
        blocks.append(block)
    return torch.cat(blocks, dim=0)


def generate_gaussian_reciprocal_filter_defect_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    model: GaussianCompensationModel,
    *,
    spacing: float = 0.04,
    maximum_radius: float = 24.0,
    filter_start: float = 10.0,
    filter_stop: float = 20.0,
    maximum_exponent: float = 48.0,
    wave_points: int = 256,
) -> CompactCoulombPairTable:
    """Tabulate the bounded correction paired with the filtered mesh."""

    if spacing <= 0.0 or maximum_radius <= 0.0:
        raise ValueError("defect table spacing and radius must be positive")
    intervals = int(np.ceil(maximum_radius / spacing))
    separations = (
        torch.arange(
            intervals + 1,
            dtype=shell_i.moments.dtype,
            device=shell_i.moments.device,
        )
        * spacing
    )
    values = gaussian_reciprocal_filter_defect_blocks(
        shell_i,
        shell_j,
        model,
        separations,
        filter_start=filter_start,
        filter_stop=filter_stop,
        maximum_exponent=maximum_exponent,
        wave_points=wave_points,
    )
    coefficients = _cubic_coefficients(
        separations.detach().cpu().numpy(), values.detach().cpu().numpy()
    )
    return CompactCoulombPairTable(
        angular_i=shell_i.angular,
        angular_j=shell_j.angular,
        radial_i=1,
        radial_j=1,
        spacing=float(spacing),
        maximum_radius=float(separations[-1]),
        coefficients=torch.as_tensor(
            coefficients, dtype=values.dtype, device=values.device
        ),
    )


def gaussian_compensation_far_basis(
    atom_count: int,
    model: GaussianCompensationModel,
    *,
    maximum_angular: int | None = None,
    angular_channels_by_atom: tuple[tuple[int, ...], ...] | None = None,
) -> CompactMultipoleBasis:
    """One normalized Gaussian compensation radial per atom and ``l``."""

    if atom_count <= 0:
        raise ValueError("Gaussian compensation basis requires atoms")
    if angular_channels_by_atom is not None:
        if maximum_angular is not None:
            raise ValueError(
                "provide maximum_angular or per-atom channels, not both"
            )
        if len(angular_channels_by_atom) != atom_count:
            raise ValueError("per-atom angular channels have the wrong size")
        channels = tuple(
            tuple(sorted({int(value) for value in values}))
            for values in angular_channels_by_atom
        )
    else:
        maximum = (
            len(model.channels) - 1
            if maximum_angular is None
            else int(maximum_angular)
        )
        if not 0 <= maximum < len(model.channels):
            raise ValueError("invalid Gaussian compensation angular cutoff")
        channels = tuple(tuple(range(maximum + 1)) for _ in range(atom_count))
    if any(
        not values
        or values[0] < 0
        or values[-1] >= len(model.channels)
        for values in channels
    ):
        raise ValueError("invalid per-atom Gaussian angular channels")
    shells = []
    start = 0
    for atom, atom_channels in enumerate(channels):
        for angular in atom_channels:
            shell = replace(
                _compensation_shell(model, angular),
                atom=atom,
                auxiliary_start=start,
            )
            shells.append(shell)
            start = shell.auxiliary_stop
    return CompactMultipoleBasis(shells=tuple(shells), naux=start)


def generate_gaussian_reciprocal_filter_defect_package(
    basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    *,
    spacing: float = 0.04,
    maximum_radius: float = 24.0,
    filter_start: float = 10.0,
    filter_stop: float = 20.0,
    maximum_exponent: float = 48.0,
    wave_points: int = 256,
) -> CompactCoulombTablePackage:
    """Build one element-independent canonical defect table per ``(l,l')``."""

    representatives = []
    type_by_angular = {}
    shell_type = []
    for shell in basis.shells:
        if shell.angular not in type_by_angular:
            type_by_angular[shell.angular] = len(representatives)
            representatives.append(shell)
        shell_type.append(type_by_angular[shell.angular])
    tables = {}
    for type_i, shell_i in enumerate(representatives):
        for type_j in range(type_i, len(representatives)):
            tables[(type_i, type_j)] = (
                generate_gaussian_reciprocal_filter_defect_table(
                    shell_i,
                    representatives[type_j],
                    model,
                    spacing=spacing,
                    maximum_radius=maximum_radius,
                    filter_start=filter_start,
                    filter_stop=filter_stop,
                    maximum_exponent=maximum_exponent,
                    wave_points=wave_points,
                )
            )
    return CompactCoulombTablePackage(
        tables=tables,
        shell_type=tuple(shell_type),
        type_fingerprint=tuple(
            f"gaussian-filter-defect:l={shell.angular}"
            for shell in representatives
        ),
    )


def _body_frame_angular_coupling(
    angular_i: int,
    angular_j: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    angular_points: int = 110,
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Exact-degree body-frame plane-wave couplings in the real basis."""

    grid = torch.as_tensor(
        _offline_angular_grid(angular_points), dtype=dtype, device=device
    )
    direction = grid[:, :3]
    weight = grid[:, 3] * (4.0 * torch.pi)
    harmonics_i = real_spherical_harmonics(angular_i, direction)
    harmonics_j = real_spherical_harmonics(angular_j, direction)
    z_axis = direction.new_tensor([[0.0, 0.0, 1.0]])
    coupled = []
    orders = tuple(range(abs(angular_i - angular_j), angular_i + angular_j + 1))
    for order in orders:
        harmonic_l = real_spherical_harmonics(order, direction)
        harmonic_z = real_spherical_harmonics(order, z_axis)[0]
        # Only M=0 survives for a body-frame displacement along z.
        index_m0 = int(torch.argmax(harmonic_z.abs()))
        gaunt = torch.einsum(
            "p,pm,pn,p->mn",
            weight,
            harmonics_i,
            harmonics_j,
            harmonic_l[:, index_m0],
        )
        coefficient = (
            4.0
            * torch.pi
            * (1j**order)
            * harmonic_z[index_m0]
            * gaunt
        )
        coupled.append(coefficient.to(torch.complex128))
    return orders, torch.stack(coupled)


def adaptive_fourier_bessel_body_frame_block(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    separation: torch.Tensor,
    *,
    model: GaussianCompensationModel | None = None,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
    ewald_radius: float | None = None,
    ewald_part: EwaldPart = "full",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Adaptive 1-D body-frame oracle with independent derivative control.

    Angular reduction is finite and exact-degree.  Radial convergence is
    measured from successive pair-specific cutoffs; no uncontrolled
    extrapolation is used.
    """

    if separation.ndim != 0 or separation.dtype != torch.float64:
        raise ValueError("adaptive body-frame oracle requires an FP64 scalar")
    orders, angular = _body_frame_angular_coupling(
        shell_i.angular,
        shell_j.angular,
        dtype=separation.dtype,
        device=separation.device,
    )
    nodes_np, weights_np = roots_legendre(segment_order)
    phase = ((-1j) ** shell_i.angular) * ((1j) ** shell_j.angular)
    values = []
    derivatives = []
    convergence = []
    previous_value = None
    previous_derivative = None
    for maximum_wave_number in maximum_wave_numbers:
        edges = np.arange(
            0.0,
            maximum_wave_number + segment_width,
            segment_width,
            dtype=np.float64,
        )
        if edges[-1] > maximum_wave_number:
            edges[-1] = maximum_wave_number
        midpoint = 0.5 * (edges[:-1] + edges[1:])
        half_width = 0.5 * (edges[1:] - edges[:-1])
        wave_number = torch.as_tensor(
            (
                midpoint[:, None]
                + half_width[:, None] * nodes_np[None]
            ).reshape(-1),
            dtype=separation.dtype,
            device=separation.device,
        )
        wave_weight = torch.as_tensor(
            (half_width[:, None] * weights_np[None]).reshape(-1),
            dtype=separation.dtype,
            device=separation.device,
        )
        compact_i = _radial_fourier_bessel(shell_i, wave_number)
        compact_j = _radial_fourier_bessel(shell_j, wave_number)
        if model is None:
            radial = torch.einsum("ka,kb->kab", compact_i, compact_j)
        else:
            compensation_i = _radial_fourier_bessel(
                _compensation_shell(model, shell_i.angular), wave_number
            )[:, 0]
            compensation_j = _radial_fourier_bessel(
                _compensation_shell(model, shell_j.angular), wave_number
            )[:, 0]
            global_i = compensation_i[:, None] * shell_i.moments[None]
            global_j = compensation_j[:, None] * shell_j.moments[None]
            residual_i = compact_i - global_i
            residual_j = compact_j - global_j
            radial = (
                torch.einsum("ka,kb->kab", residual_i, residual_j)
                + torch.einsum("ka,kb->kab", residual_i, global_j)
                + torch.einsum("ka,kb->kab", global_i, residual_j)
            )
        radial = radial * _ewald_reciprocal_partition(
            wave_number,
            ewald_radius=ewald_radius,
            part=ewald_part,
        )[:, None, None]
        argument = (
            wave_number * separation
        ).detach().cpu().numpy()
        bessel = torch.as_tensor(
            np.stack([spherical_jn(order, argument) for order in orders]),
            dtype=separation.dtype,
            device=separation.device,
        )
        bessel_derivative = torch.as_tensor(
            np.stack(
                [
                    spherical_jn(order, argument, derivative=True)
                    for order in orders
                ]
            ),
            dtype=separation.dtype,
            device=separation.device,
        ) * wave_number[None]
        angular_value = torch.einsum(
            "lmn,lk->kmn", angular, bessel.to(angular.dtype)
        )
        angular_derivative = torch.einsum(
            "lmn,lk->kmn",
            angular,
            bessel_derivative.to(angular.dtype),
        )
        value = (
            8.0
            * torch.real(
                phase
                * torch.einsum(
                    "k,kab,kmn->ambn",
                    wave_weight.to(angular.dtype),
                    radial.to(angular.dtype),
                    angular_value,
                )
            )
        ).reshape(
            shell_i.radial_channels * shell_i.angular_channels,
            shell_j.radial_channels * shell_j.angular_channels,
        )
        derivative = (
            8.0
            * torch.real(
                phase
                * torch.einsum(
                    "k,kab,kmn->ambn",
                    wave_weight.to(angular.dtype),
                    radial.to(angular.dtype),
                    angular_derivative,
                )
            )
        ).reshape_as(value)
        values.append(value)
        derivatives.append(derivative)
        if previous_value is not None:
            value_error = float(
                torch.linalg.matrix_norm(value - previous_value, ord=2)
            )
            derivative_error = float(
                torch.linalg.matrix_norm(
                    derivative - previous_derivative, ord=2
                )
            )
            scale = max(
                float(torch.linalg.matrix_norm(value, ord=2)),
                absolute_tolerance,
            )
            derivative_scale = max(
                float(torch.linalg.matrix_norm(derivative, ord=2)),
                absolute_tolerance,
            )
            convergence.append(
                {
                    "maximum_wave_number": maximum_wave_number,
                    "value_operator_error": value_error,
                    "value_relative_error": value_error / scale,
                    "derivative_operator_error": derivative_error,
                    "derivative_relative_error": (
                        derivative_error / derivative_scale
                    ),
                }
            )
        previous_value = value
        previous_derivative = derivative
    last = convergence[-1] if convergence else {}
    qualified = bool(
        last
        and last["value_operator_error"] <= max(
            absolute_tolerance,
            relative_tolerance
            * float(torch.linalg.matrix_norm(values[-1], ord=2)),
        )
        and last["derivative_operator_error"] <= max(
            absolute_tolerance,
            relative_tolerance
            * float(torch.linalg.matrix_norm(derivatives[-1], ord=2)),
        )
    )
    return values[-1], derivatives[-1], {
        "cutoff_convergence": convergence,
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
        "qualified": qualified,
    }


def generate_adaptive_body_frame_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    model: GaussianCompensationModel | None = None,
    spacing: float = 0.05,
    maximum_radius: float | None = None,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
    translated_tail_fraction: float | None = None,
    translated_tail_angular_points: int = 302,
) -> tuple[CompactCoulombPairTable, tuple[dict, ...]]:
    """Generate a Hermite table from qualified Fourier--Bessel blocks.

    Production tables are pure reciprocal radial reductions.  The optional
    translated-density tail is retained only as an explicitly requested
    diagnostic for old checkpoints; it must never be enabled by a production
    package because its geometry derivative inherits finite angular-grid
    noise.
    """

    if spacing <= 0.0:
        raise ValueError("table spacing must be positive")
    if maximum_radius is None:
        # The tabulated object is the compact-minus-compensation correction,
        # not merely the compact/compact interaction.  Its cross terms remain
        # nonzero while either the compact radial function or its compensation
        # density is in support.  Truncating at ``r_c,i + r_c,j`` therefore
        # drops a finite annulus whenever a compensation channel is wider than
        # its compact shell (notably the diffuse C auxiliary s channels).
        #
        # Use the support of the residual representation on each centre.  At
        # the sum of these radii the correction and its first derivative are
        # analytically zero, which is the boundary condition enforced below.
        if model is None:
            support_i = shell_i.cutoff
            support_j = shell_j.cutoff
        else:
            support_i = max(
                shell_i.cutoff, model.channel(shell_i.angular).cutoff
            )
            support_j = max(
                shell_j.cutoff, model.channel(shell_j.angular).cutoff
            )
        maximum_radius = support_i + support_j
    intervals = int(np.ceil(maximum_radius / spacing))
    radius = np.arange(intervals + 1, dtype=np.float64) * spacing
    values, derivatives, reports = (
        _batched_adaptive_fourier_bessel_body_frame_blocks(
            shell_i,
            shell_j,
            torch.from_numpy(radius),
            model=model,
            maximum_wave_numbers=maximum_wave_numbers,
            segment_width=segment_width,
            segment_order=segment_order,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
    )
    if model is not None and translated_tail_fraction is not None:
        if not 0.0 < translated_tail_fraction < 1.0:
            raise ValueError("translated tail fraction must lie in (0,1)")
        tail_start = int(
            np.searchsorted(
                radius,
                translated_tail_fraction * maximum_radius,
                side="left",
            )
        )
        halo_start = max(0, tail_start - 2)
        direct_radius = torch.from_numpy(radius[halo_start:]).to(
            dtype=values.dtype,
            device=values.device,
        )
        direct_values = compact_local_correction_blocks(
            shell_i,
            shell_j,
            model,
            direct_radius,
            angular_points=translated_tail_angular_points,
        )
        direct_derivatives = _uniform_five_point_derivative(
            direct_values, spacing
        )
        offset = tail_start - halo_start
        values[tail_start:] = direct_values[offset:]
        derivatives[tail_start:] = direct_derivatives[offset:]
        # At the combined compact-support boundary the local correction and
        # its radial derivative are analytically zero.  Enforcing that exact
        # endpoint prevents the final Hermite interval from carrying a
        # numerically meaningless periodic-image tail.
        values[-1].zero_()
        derivatives[-1].zero_()
    elif model is not None:
        # Moment matching makes the compact local correction and its first
        # derivative exactly zero at and beyond the combined support.  Apply
        # that analytic boundary condition to the pure Fourier--Bessel table
        # instead of retaining a finite-k ringing residue in its last knot.
        values[-1].zero_()
        derivatives[-1].zero_()
    for separation, report in zip(radius, reports, strict=True):
        if not report["qualified"]:
            raise RuntimeError(
                "adaptive body-frame oracle did not meet its cutoff gate "
                f"at R={separation:.8f}"
            )
    coefficients = _hermite_coefficients(
        radius,
        values.detach().cpu().numpy(),
        derivatives.detach().cpu().numpy(),
    )
    table = CompactCoulombPairTable(
        angular_i=shell_i.angular,
        angular_j=shell_j.angular,
        radial_i=shell_i.radial_channels,
        radial_j=shell_j.radial_channels,
        spacing=spacing,
        maximum_radius=float(radius[-1]),
        coefficients=torch.from_numpy(coefficients),
    )
    return table, tuple(reports)


def _uniform_five_point_derivative(
    values: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    """Differentiate a uniformly sampled tensor along its first axis."""

    if values.shape[0] < 5:
        return torch.gradient(
            values, spacing=(spacing,), dim=(0,), edge_order=2
        )[0]
    derivative = torch.gradient(
        values, spacing=(spacing,), dim=(0,), edge_order=2
    )[0]
    derivative[2:-2] = (
        values[:-4]
        - 8.0 * values[1:-3]
        + 8.0 * values[3:-1]
        - values[4:]
    ) / (12.0 * spacing)
    return derivative


def _batched_adaptive_fourier_bessel_body_frame_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    separations: torch.Tensor,
    *,
    model: GaussianCompensationModel | None = None,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
    separation_chunk_size: int = 32,
    ewald_radius: float | None = None,
    ewald_part: EwaldPart = "full",
) -> tuple[torch.Tensor, torch.Tensor, tuple[dict, ...]]:
    """Evaluate one shell pair at many separations with shared transforms.

    Radial Fourier--Bessel transforms depend on the shell pair and reciprocal
    quadrature, but not on the inter-centre separation.  Sharing them across
    all Hermite knots removes the dominant duplicate work in offline table
    generation without changing the quadrature or convergence criterion.
    """

    if (
        separations.ndim != 1
        or separations.dtype != torch.float64
        or separation_chunk_size < 1
    ):
        raise ValueError("expected an FP64 separation vector and positive chunk")
    orders, angular = _body_frame_angular_coupling(
        shell_i.angular,
        shell_j.angular,
        dtype=separations.dtype,
        device=separations.device,
    )
    nodes_np, weights_np = roots_legendre(segment_order)
    phase = ((-1j) ** shell_i.angular) * ((1j) ** shell_j.angular)
    values_by_cutoff = []
    derivatives_by_cutoff = []
    for maximum_wave_number in maximum_wave_numbers:
        edges = np.arange(
            0.0,
            maximum_wave_number + segment_width,
            segment_width,
            dtype=np.float64,
        )
        if edges[-1] > maximum_wave_number:
            edges[-1] = maximum_wave_number
        midpoint = 0.5 * (edges[:-1] + edges[1:])
        half_width = 0.5 * (edges[1:] - edges[:-1])
        wave_number = torch.as_tensor(
            (
                midpoint[:, None]
                + half_width[:, None] * nodes_np[None]
            ).reshape(-1),
            dtype=separations.dtype,
            device=separations.device,
        )
        wave_weight = torch.as_tensor(
            (half_width[:, None] * weights_np[None]).reshape(-1),
            dtype=separations.dtype,
            device=separations.device,
        )
        compact_i = _radial_fourier_bessel(shell_i, wave_number)
        compact_j = _radial_fourier_bessel(shell_j, wave_number)
        if model is None:
            radial = torch.einsum("ka,kb->kab", compact_i, compact_j)
        else:
            compensation_i = _radial_fourier_bessel(
                _compensation_shell(model, shell_i.angular), wave_number
            )[:, 0]
            compensation_j = _radial_fourier_bessel(
                _compensation_shell(model, shell_j.angular), wave_number
            )[:, 0]
            global_i = compensation_i[:, None] * shell_i.moments[None]
            global_j = compensation_j[:, None] * shell_j.moments[None]
            residual_i = compact_i - global_i
            residual_j = compact_j - global_j
            radial = (
                torch.einsum("ka,kb->kab", residual_i, residual_j)
                + torch.einsum("ka,kb->kab", residual_i, global_j)
                + torch.einsum("ka,kb->kab", global_i, residual_j)
            )
        radial = radial * _ewald_reciprocal_partition(
            wave_number,
            ewald_radius=ewald_radius,
            part=ewald_part,
        )[:, None, None]
        cutoff_values = []
        cutoff_derivatives = []
        for start in range(0, len(separations), separation_chunk_size):
            current = separations[start : start + separation_chunk_size]
            argument = (
                current[:, None] * wave_number[None]
            ).detach().cpu().numpy()
            bessel = torch.as_tensor(
                np.stack(
                    [spherical_jn(order, argument) for order in orders]
                ),
                dtype=separations.dtype,
                device=separations.device,
            )
            bessel_derivative = torch.as_tensor(
                np.stack(
                    [
                        spherical_jn(order, argument, derivative=True)
                        for order in orders
                    ]
                ),
                dtype=separations.dtype,
                device=separations.device,
            ) * wave_number[None, None]
            angular_value = torch.einsum(
                "lmn,lrk->rkmn", angular, bessel.to(angular.dtype)
            )
            angular_derivative = torch.einsum(
                "lmn,lrk->rkmn",
                angular,
                bessel_derivative.to(angular.dtype),
            )
            cutoff_values.append(
                (
                    8.0
                    * torch.real(
                        phase
                        * torch.einsum(
                            "k,kab,rkmn->rambn",
                            wave_weight.to(angular.dtype),
                            radial.to(angular.dtype),
                            angular_value,
                        )
                    )
                ).reshape(
                    len(current),
                    shell_i.radial_channels * shell_i.angular_channels,
                    shell_j.radial_channels * shell_j.angular_channels,
                )
            )
            cutoff_derivatives.append(
                (
                    8.0
                    * torch.real(
                        phase
                        * torch.einsum(
                            "k,kab,rkmn->rambn",
                            wave_weight.to(angular.dtype),
                            radial.to(angular.dtype),
                            angular_derivative,
                        )
                    )
                ).reshape_as(cutoff_values[-1])
            )
        values_by_cutoff.append(torch.cat(cutoff_values))
        derivatives_by_cutoff.append(torch.cat(cutoff_derivatives))

    reports = []
    value = values_by_cutoff[-1]
    derivative = derivatives_by_cutoff[-1]
    for index in range(len(separations)):
        convergence = []
        for cutoff_index in range(1, len(maximum_wave_numbers)):
            current_value = values_by_cutoff[cutoff_index][index]
            previous_value = values_by_cutoff[cutoff_index - 1][index]
            current_derivative = derivatives_by_cutoff[cutoff_index][index]
            previous_derivative = derivatives_by_cutoff[
                cutoff_index - 1
            ][index]
            value_error = float(
                torch.linalg.matrix_norm(
                    current_value - previous_value, ord=2
                )
            )
            derivative_error = float(
                torch.linalg.matrix_norm(
                    current_derivative - previous_derivative, ord=2
                )
            )
            value_scale = max(
                float(torch.linalg.matrix_norm(current_value, ord=2)),
                absolute_tolerance,
            )
            derivative_scale = max(
                float(torch.linalg.matrix_norm(current_derivative, ord=2)),
                absolute_tolerance,
            )
            convergence.append(
                {
                    "maximum_wave_number": maximum_wave_numbers[cutoff_index],
                    "value_operator_error": value_error,
                    "value_relative_error": value_error / value_scale,
                    "derivative_operator_error": derivative_error,
                    "derivative_relative_error": (
                        derivative_error / derivative_scale
                    ),
                }
            )
        last = convergence[-1] if convergence else {}
        reports.append(
            {
                "cutoff_convergence": convergence,
                "relative_tolerance": relative_tolerance,
                "absolute_tolerance": absolute_tolerance,
                "qualified": bool(
                    last
                    and last["value_operator_error"]
                    <= max(
                        absolute_tolerance,
                        relative_tolerance
                        * float(torch.linalg.matrix_norm(value[index], ord=2)),
                    )
                    and last["derivative_operator_error"]
                    <= max(
                        absolute_tolerance,
                        relative_tolerance
                        * float(
                            torch.linalg.matrix_norm(
                                derivative[index], ord=2
                            )
                        ),
                    )
                ),
            }
        )
    return value, derivative, tuple(reports)


def range_separated_fourier_bessel_body_frame_blocks(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    separations: torch.Tensor,
    *,
    ewald_radius: float,
    part: EwaldPart,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
    separation_chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, tuple[dict, ...]]:
    """Exact continuous compact-auxiliary Ewald pair oracle.

    ``part`` selects the full Coulomb kernel, the real-space short-range
    ``erfc(r/r0)/r`` kernel, or the reciprocal long-range
    ``erf(r/r0)/r`` kernel.  Both values and analytic derivatives with
    respect to the scalar centre separation are returned in the canonical
    body frame.

    This routine is the common authority for isolated and future periodic
    implementations.  It contains no mesh, cutoff, image, or domain
    approximation.
    """

    return _batched_adaptive_fourier_bessel_body_frame_blocks(
        shell_i,
        shell_j,
        separations,
        maximum_wave_numbers=maximum_wave_numbers,
        segment_width=segment_width,
        segment_order=segment_order,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        separation_chunk_size=separation_chunk_size,
        ewald_radius=ewald_radius,
        ewald_part=part,
    )


def generate_ewald_short_range_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    ewald_radius: float,
    spacing: float = 0.05,
    maximum_radius: float | None = None,
    tail_extent: float = 6.0,
    tail_tolerance: float = 1.0e-10,
    enforce_zero_tail: bool = True,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
) -> tuple[CompactCoulombPairTable, tuple[dict, ...]]:
    """Tabulate the screened compact pair operator and analytic derivative.

    The continuous oracle is exact.  For a standalone finite-support table,
    the default extends six Ewald radii beyond the compact supports and
    refuses to truncate unless its endpoint satisfies ``tail_tolerance``.
    Positive local-domain assembly may set ``enforce_zero_tail=False`` and
    tabulate only the maximum domain-pair diameter: its smooth partition
    weights vanish before the table boundary, so the table itself is never
    used as a hard physical cutoff.
    """

    return _generate_ewald_pair_table(
        shell_i,
        shell_j,
        ewald_radius=ewald_radius,
        part="short",
        spacing=spacing,
        maximum_radius=maximum_radius,
        tail_extent=tail_extent,
        tail_tolerance=tail_tolerance,
        enforce_zero_tail=enforce_zero_tail,
        maximum_wave_numbers=maximum_wave_numbers,
        segment_width=segment_width,
        segment_order=segment_order,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def generate_ewald_long_range_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    ewald_radius: float,
    maximum_radius: float,
    spacing: float = 0.05,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
    relative_tolerance: float = 2.5e-3,
    absolute_tolerance: float = 1e-8,
) -> tuple[CompactCoulombPairTable, tuple[dict, ...]]:
    """Tabulate the nonlocal ``erf(r/r0)/r`` pair authority.

    This table is an offline finite-system diagnostic, not the production
    long-range representation: the long-range kernel has no finite cutoff.
    ``maximum_radius`` must therefore cover every centre separation audited.
    """

    return _generate_ewald_pair_table(
        shell_i,
        shell_j,
        ewald_radius=ewald_radius,
        part="long",
        spacing=spacing,
        maximum_radius=maximum_radius,
        tail_extent=1.0,
        tail_tolerance=1.0,
        enforce_zero_tail=False,
        maximum_wave_numbers=maximum_wave_numbers,
        segment_width=segment_width,
        segment_order=segment_order,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def _generate_ewald_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    ewald_radius: float,
    part: Literal["short", "long"],
    spacing: float,
    maximum_radius: float | None,
    tail_extent: float,
    tail_tolerance: float,
    enforce_zero_tail: bool,
    maximum_wave_numbers: tuple[float, ...],
    segment_width: float,
    segment_order: int,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> tuple[CompactCoulombPairTable, tuple[dict, ...]]:
    """Shared Hermite-table builder for either half of the Ewald split."""

    if ewald_radius <= 0.0 or spacing <= 0.0:
        raise ValueError("Ewald radius and table spacing must be positive")
    if tail_extent <= 0.0 or tail_tolerance <= 0.0:
        raise ValueError("short-range tail controls must be positive")
    if maximum_radius is None:
        maximum_radius = (
            shell_i.cutoff
            + shell_j.cutoff
            + tail_extent * float(ewald_radius)
        )
    if maximum_radius <= 0.0:
        raise ValueError("short-range table radius must be positive")
    intervals = int(np.ceil(maximum_radius / spacing))
    radius = torch.arange(intervals + 1, dtype=torch.float64) * spacing
    values, derivatives, reports = (
        range_separated_fourier_bessel_body_frame_blocks(
            shell_i,
            shell_j,
            radius,
            ewald_radius=ewald_radius,
            part=part,
            maximum_wave_numbers=maximum_wave_numbers,
            segment_width=segment_width,
            segment_order=segment_order,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
    )
    for separation, report in zip(radius, reports, strict=True):
        if not report["qualified"]:
            raise RuntimeError(
                "screened Fourier--Bessel oracle did not meet its cutoff "
                f"gate at R={float(separation):.8f}"
            )
    endpoint_value = float(torch.linalg.matrix_norm(values[-1], ord=2))
    endpoint_derivative = float(
        torch.linalg.matrix_norm(derivatives[-1], ord=2)
    )
    if (
        enforce_zero_tail
        and max(endpoint_value, endpoint_derivative) > tail_tolerance
    ):
        raise RuntimeError(
            "short-range Ewald table truncates a non-negligible tail: "
            f"value={endpoint_value:.3e}, derivative={endpoint_derivative:.3e}, "
            f"tolerance={tail_tolerance:.3e}"
        )
    if enforce_zero_tail:
        values[-1].zero_()
        derivatives[-1].zero_()
    coefficients = _hermite_coefficients(
        radius.numpy(),
        values.detach().cpu().numpy(),
        derivatives.detach().cpu().numpy(),
    )
    return (
        CompactCoulombPairTable(
            angular_i=shell_i.angular,
            angular_j=shell_j.angular,
            radial_i=shell_i.radial_channels,
            radial_j=shell_j.radial_channels,
            spacing=float(spacing),
            maximum_radius=float(radius[-1]),
            coefficients=torch.from_numpy(coefficients),
        ),
        reports,
    )


def generate_compact_coulomb_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    *,
    spacing: float = 0.02,
    angular_points: int = 302,
) -> CompactCoulombPairTable:
    maximum_radius = shell_i.cutoff + shell_j.cutoff
    intervals = int(np.ceil(maximum_radius / spacing))
    separations = (
        torch.arange(
            intervals + 1,
            dtype=shell_i.moments.dtype,
            device=shell_i.moments.device,
        )
        * spacing
    )
    values = compact_coulomb_blocks(
        shell_i,
        shell_j,
        separations,
        angular_points=angular_points,
    )
    coefficients = _cubic_coefficients(
        separations.detach().cpu().numpy(),
        values.detach().cpu().numpy(),
    )
    return CompactCoulombPairTable(
        angular_i=shell_i.angular,
        angular_j=shell_j.angular,
        radial_i=shell_i.radial_channels,
        radial_j=shell_j.radial_channels,
        spacing=spacing,
        maximum_radius=intervals * spacing,
        coefficients=torch.as_tensor(
            coefficients,
            dtype=values.dtype,
            device=values.device,
        ),
    )


def generate_local_correction_pair_table(
    shell_i: CompactMultipoleShell,
    shell_j: CompactMultipoleShell,
    model: GaussianCompensationModel,
    *,
    spacing: float = 0.02,
    angular_points: int = 302,
    method: str = "translated-density",
    maximum_wave_number: float = 80.0,
    wave_points: int = 512,
    fourier_tail_fraction: float = 0.6,
) -> CompactCoulombPairTable:
    maximum_radius = max(shell_i.cutoff, model.channel(shell_i.angular).cutoff) + max(
        shell_j.cutoff, model.channel(shell_j.angular).cutoff
    )
    intervals = int(np.ceil(maximum_radius / spacing))
    separations = (
        torch.arange(
            intervals + 1,
            dtype=shell_i.moments.dtype,
            device=shell_i.moments.device,
        )
        * spacing
    )
    if method == "translated-density":
        values = compact_local_correction_blocks(
            shell_i,
            shell_j,
            model,
            separations,
            angular_points=angular_points,
        )
    elif method == "fourier-bessel":
        values = fourier_bessel_local_correction_blocks(
            shell_i,
            shell_j,
            model,
            separations,
            maximum_wave_number=maximum_wave_number,
            wave_points=wave_points,
            angular_points=angular_points,
        )
        tail_start = fourier_tail_fraction * maximum_radius
        tail = separations >= tail_start
        if bool(tail.any()):
            values[tail] = compact_local_correction_blocks(
                shell_i,
                shell_j,
                model,
                separations[tail],
                angular_points=angular_points,
            )
    else:
        raise ValueError(f"unknown local correction table method {method!r}")
    coefficients = _cubic_coefficients(
        separations.detach().cpu().numpy(),
        values.detach().cpu().numpy(),
    )
    return CompactCoulombPairTable(
        angular_i=shell_i.angular,
        angular_j=shell_j.angular,
        radial_i=shell_i.radial_channels,
        radial_j=shell_j.radial_channels,
        spacing=spacing,
        maximum_radius=intervals * spacing,
        coefficients=torch.as_tensor(
            coefficients,
            dtype=values.dtype,
            device=values.device,
        ),
    )


def evaluate_compact_coulomb_pair_table(
    table: CompactCoulombPairTable,
    displacement: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    scaled = radius / table.spacing
    interval = torch.floor(scaled).long().clamp(0, table.coefficients.shape[0] - 1)
    coordinate = (scaled - interval).clamp(0.0, 1.0)
    a0, a1, a2, a3 = table.coefficients[interval].unbind(-1)
    t = coordinate[..., None, None]
    canonical = a0 + t * (a1 + t * (a2 + t * a3))
    radial_derivative = (a1 + t * (2.0 * a2 + t * 3.0 * a3)) / table.spacing
    rotation = rotation_z_to_vector(displacement)
    left = contracted_spherical_rotation(table.angular_i, table.radial_i, rotation)
    right = contracted_spherical_rotation(table.angular_j, table.radial_j, rotation)
    block = left.transpose(-1, -2) @ canonical @ right
    derivative = left.transpose(-1, -2) @ radial_derivative @ right
    outside = radius > table.maximum_radius
    return (
        block.masked_fill(outside[..., None, None], 0.0),
        derivative.masked_fill(outside[..., None, None], 0.0),
    )


def _evaluate_heterogeneous_compact_coulomb_tables(
    tables: tuple[CompactCoulombPairTable, ...],
    table_index: torch.Tensor,
    displacement: torch.Tensor,
) -> torch.Tensor:
    """Evaluate same-shaped canonical tables in one rotation kernel batch."""

    if not tables:
        raise ValueError("heterogeneous table batch must be nonempty")
    shape = (
        tables[0].angular_i,
        tables[0].angular_j,
        tables[0].radial_i,
        tables[0].radial_j,
    )
    if any(
        (
            table.angular_i,
            table.angular_j,
            table.radial_i,
            table.radial_j,
        )
        != shape
        for table in tables
    ):
        raise ValueError("heterogeneous table batch has incompatible shapes")
    cache_key = (tuple(id(table) for table in tables), str(displacement.device))
    cached = _HETEROGENEOUS_TABLE_TENSOR_CACHE.get(cache_key)
    if cached is None:
        coefficient_offsets = []
        offset = 0
        for table in tables:
            coefficient_offsets.append(offset)
            offset += table.coefficients.shape[0]
        cached = (
            torch.cat([table.coefficients for table in tables], dim=0),
            torch.tensor(
                coefficient_offsets,
                dtype=torch.long,
                device=displacement.device,
            ),
            displacement.new_tensor([table.spacing for table in tables]),
            displacement.new_tensor(
                [table.maximum_radius for table in tables]
            ),
            torch.tensor(
                [table.coefficients.shape[0] for table in tables],
                dtype=torch.long,
                device=displacement.device,
            ),
        )
        _HETEROGENEOUS_TABLE_TENSOR_CACHE[cache_key] = cached
    coefficients, offsets, spacing, maximum, interval_count = cached
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    scaled = radius / spacing[table_index]
    local_interval = torch.floor(scaled).long()
    local_interval = torch.minimum(
        local_interval.clamp_min(0), interval_count[table_index] - 1
    )
    coordinate = (scaled - local_interval).clamp(0.0, 1.0)
    a0, a1, a2, a3 = coefficients[
        offsets[table_index] + local_interval
    ].unbind(-1)
    t = coordinate[..., None, None]
    canonical = a0 + t * (a1 + t * (a2 + t * a3))
    rotation = rotation_z_to_vector(displacement)
    angular_i, angular_j, radial_i, radial_j = shape
    left = contracted_spherical_rotation(angular_i, radial_i, rotation)
    right = contracted_spherical_rotation(angular_j, radial_j, rotation)
    block = left.transpose(-1, -2) @ canonical @ right
    outside = radius > maximum[table_index]
    return block.masked_fill(outside[..., None, None], 0.0)


def assemble_dense_compact_coulomb_metric(
    basis,
    centers: torch.Tensor,
    *,
    angular_points: int = 302,
) -> torch.Tensor:
    """Dense free-space certification metric from compact radial functions."""

    metric = centers.new_zeros(basis.naux, basis.naux)
    for shell_i, left_shell in enumerate(basis.shells):
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            displacement = centers[right_shell.atom] - centers[left_shell.atom]
            distance = torch.linalg.vector_norm(displacement)
            canonical = compact_coulomb_blocks(
                left_shell,
                right_shell,
                distance[None],
                angular_points=angular_points,
            )[0]
            rotation = rotation_z_to_vector(displacement)
            left_rotation = contracted_spherical_rotation(
                left_shell.angular,
                left_shell.radial_channels,
                rotation,
            )
            right_rotation = contracted_spherical_rotation(
                right_shell.angular,
                right_shell.radial_channels,
                rotation,
            )
            block = left_rotation.transpose(-1, -2) @ canonical @ right_rotation
            row = slice(
                left_shell.auxiliary_start,
                left_shell.auxiliary_stop,
            )
            column = slice(
                right_shell.auxiliary_start,
                right_shell.auxiliary_stop,
            )
            metric[row, column] = block
            if shell_i != shell_j:
                metric[column, row] = block.mT
    return metric


def assemble_dense_range_separated_coulomb_metric(
    basis: CompactMultipoleBasis,
    centers: torch.Tensor,
    *,
    ewald_radius: float,
    part: EwaldPart,
    maximum_wave_numbers: tuple[float, ...] = (40.0, 60.0, 80.0, 120.0),
    segment_width: float = 2.0,
    segment_order: int = 24,
) -> torch.Tensor:
    """Dense continuous Ewald metric authority for compact auxiliaries.

    This is intentionally an offline certification path.  Production uses a
    positive mesh Gram for the long-range part and overlapping local domains
    for the screened part, while this routine provides their common dense
    free-space reference without either approximation.
    """

    if centers.shape != (max(shell.atom for shell in basis.shells) + 1, 3):
        raise ValueError("centre array is incompatible with compact basis")
    metric = centers.new_zeros(basis.naux, basis.naux)
    for shell_i, left_shell in enumerate(basis.shells):
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            displacement = centers[right_shell.atom] - centers[left_shell.atom]
            distance = torch.linalg.vector_norm(displacement).reshape(1)
            canonical, _derivative, _reports = (
                range_separated_fourier_bessel_body_frame_blocks(
                    left_shell,
                    right_shell,
                    distance,
                    ewald_radius=ewald_radius,
                    part=part,
                    maximum_wave_numbers=maximum_wave_numbers,
                    segment_width=segment_width,
                    segment_order=segment_order,
                )
            )
            rotation = rotation_z_to_vector(displacement)
            left_rotation = contracted_spherical_rotation(
                left_shell.angular,
                left_shell.radial_channels,
                rotation,
            )
            right_rotation = contracted_spherical_rotation(
                right_shell.angular,
                right_shell.radial_channels,
                rotation,
            )
            block = left_rotation.mT @ canonical[0] @ right_rotation
            row = slice(left_shell.auxiliary_start, left_shell.auxiliary_stop)
            column = slice(
                right_shell.auxiliary_start, right_shell.auxiliary_stop
            )
            metric[row, column] = block
            if shell_i != shell_j:
                metric[column, row] = block.mT
    return metric


def assemble_dense_local_correction_metric(
    basis,
    centers: torch.Tensor,
    model: GaussianCompensationModel,
    *,
    angular_points: int = 302,
    cell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense compact-minus-compensation assembly.

    With ``cell`` present, every lattice image whose local-correction support
    overlaps is included.  Minimum-image assembly is not sufficient when a
    support diameter approaches a cell dimension.
    """

    metric = centers.new_zeros(basis.naux, basis.naux)
    translation_cache = {}

    def translations(maximum):
        if cell is None:
            return centers.new_zeros(1, 3)
        key = float(maximum)
        if key not in translation_cache:
            minimum_lattice_length = torch.linalg.svdvals(cell).min()
            extent = int(torch.ceil(maximum / minimum_lattice_length).item()) + 1
            integer = torch.tensor(
                list(itertools.product(range(-extent, extent + 1), repeat=3)),
                dtype=centers.dtype,
                device=centers.device,
            )
            translation_cache[key] = integer @ cell
        return translation_cache[key]

    for shell_i, left_shell in enumerate(basis.shells):
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            maximum = max(
                left_shell.cutoff,
                model.channel(left_shell.angular).cutoff,
            ) + max(
                right_shell.cutoff,
                model.channel(right_shell.angular).cutoff,
            )
            base = centers[right_shell.atom] - centers[left_shell.atom]
            block = centers.new_zeros(
                left_shell.radial_channels * left_shell.angular_channels,
                right_shell.radial_channels * right_shell.angular_channels,
            )
            for translation in translations(maximum):
                displacement = base + translation
                distance = torch.linalg.vector_norm(displacement)
                if bool(distance >= maximum):
                    continue
                canonical = compact_local_correction_blocks(
                    left_shell,
                    right_shell,
                    model,
                    distance[None],
                    angular_points=angular_points,
                )[0]
                rotation = rotation_z_to_vector(displacement)
                left_rotation = contracted_spherical_rotation(
                    left_shell.angular,
                    left_shell.radial_channels,
                    rotation,
                )
                right_rotation = contracted_spherical_rotation(
                    right_shell.angular,
                    right_shell.radial_channels,
                    rotation,
                )
                block = block + (
                    left_rotation.transpose(-1, -2)
                    @ canonical
                    @ right_rotation
                )
            row = slice(
                left_shell.auxiliary_start,
                left_shell.auxiliary_stop,
            )
            column = slice(
                right_shell.auxiliary_start,
                right_shell.auxiliary_stop,
            )
            metric[row, column] = block
            if shell_i != shell_j:
                metric[column, row] = block.mT
    return metric


def contracted_local_correction_metric_force(
    basis,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
    model: GaussianCompensationModel,
    *,
    angular_points: int = 302,
    cell: torch.Tensor | None = None,
) -> ContractedLocalMetricForce:
    """Stream ``-1/2 c^T M_local c`` and its coordinate force by shell pair.

    The dense local metric is convenient for the auxiliary solve, but
    retaining its complete construction graph is unnecessarily expensive.
    This routine contracts each canonical shell-pair block with the detached
    stationary coefficients, accumulates its coordinate VJP immediately, and
    releases the pair graph before advancing.
    """

    if not centers.requires_grad:
        raise ValueError("metric-force centers must require gradients")
    if coefficients.requires_grad:
        raise ValueError("stationary metric coefficients must be detached")
    if coefficients.shape != (basis.naux,):
        raise ValueError("metric coefficient dimension disagrees with basis")
    translation_cache = {}

    def translations(maximum):
        if cell is None:
            return centers.new_zeros(1, 3)
        key = float(maximum)
        if key not in translation_cache:
            minimum_lattice_length = torch.linalg.svdvals(cell).min()
            extent = int(torch.ceil(maximum / minimum_lattice_length).item()) + 1
            integer = torch.tensor(
                list(itertools.product(range(-extent, extent + 1), repeat=3)),
                dtype=centers.dtype,
                device=centers.device,
            )
            translation_cache[key] = integer @ cell
        return translation_cache[key]

    quadratic = centers.new_zeros(())
    gradient = torch.zeros_like(centers)
    for shell_i, left_shell in enumerate(basis.shells):
        left = coefficients[
            left_shell.auxiliary_start : left_shell.auxiliary_stop
        ]
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            right = coefficients[
                right_shell.auxiliary_start : right_shell.auxiliary_stop
            ]
            maximum = max(
                left_shell.cutoff,
                model.channel(left_shell.angular).cutoff,
            ) + max(
                right_shell.cutoff,
                model.channel(right_shell.angular).cutoff,
            )
            base = centers[right_shell.atom] - centers[left_shell.atom]
            block = centers.new_zeros(left.numel(), right.numel())
            for translation in translations(maximum):
                displacement = base + translation
                distance = torch.linalg.vector_norm(displacement)
                if bool(distance.detach() >= maximum):
                    continue
                canonical = compact_local_correction_blocks(
                    left_shell,
                    right_shell,
                    model,
                    distance[None],
                    angular_points=angular_points,
                )[0]
                rotation = rotation_z_to_vector(displacement)
                left_rotation = contracted_spherical_rotation(
                    left_shell.angular,
                    left_shell.radial_channels,
                    rotation,
                )
                right_rotation = contracted_spherical_rotation(
                    right_shell.angular,
                    right_shell.radial_channels,
                    rotation,
                )
                block = block + (
                    left_rotation.transpose(-1, -2)
                    @ canonical
                    @ right_rotation
                )
            multiplicity = 1.0 if shell_i == shell_j else 2.0
            pair_quadratic = multiplicity * torch.dot(left, block @ right)
            pair_gradient = (
                torch.autograd.grad(
                    pair_quadratic,
                    centers,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]
                if pair_quadratic.requires_grad
                else None
            )
            quadratic = quadratic + pair_quadratic.detach()
            if pair_gradient is not None:
                gradient = gradient + pair_gradient.detach()
    return ContractedLocalMetricForce(
        energy=-0.5 * quadratic,
        force=0.5 * gradient,
    )


def contracted_compact_coulomb_metric_force(
    basis,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
    *,
    angular_points: int = 302,
) -> ContractedLocalMetricForce:
    """Stream the complete free-space compact Coulomb metric VJP."""

    if not centers.requires_grad:
        raise ValueError("metric-force centers must require gradients")
    if coefficients.requires_grad:
        raise ValueError("stationary metric coefficients must be detached")
    if coefficients.shape != (basis.naux,):
        raise ValueError("metric coefficient dimension disagrees with basis")
    quadratic = centers.new_zeros(())
    gradient = torch.zeros_like(centers)
    for shell_i, left_shell in enumerate(basis.shells):
        left = coefficients[
            left_shell.auxiliary_start : left_shell.auxiliary_stop
        ]
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            right = coefficients[
                right_shell.auxiliary_start : right_shell.auxiliary_stop
            ]
            displacement = (
                centers[right_shell.atom] - centers[left_shell.atom]
            )
            canonical = compact_coulomb_blocks(
                left_shell,
                right_shell,
                torch.linalg.vector_norm(displacement)[None],
                angular_points=angular_points,
            )[0]
            rotation = rotation_z_to_vector(displacement)
            left_rotation = contracted_spherical_rotation(
                left_shell.angular,
                left_shell.radial_channels,
                rotation,
            )
            right_rotation = contracted_spherical_rotation(
                right_shell.angular,
                right_shell.radial_channels,
                rotation,
            )
            block = (
                left_rotation.transpose(-1, -2)
                @ canonical
                @ right_rotation
            )
            multiplicity = 1.0 if shell_i == shell_j else 2.0
            pair_quadratic = multiplicity * torch.dot(left, block @ right)
            pair_gradient = (
                torch.autograd.grad(
                    pair_quadratic,
                    centers,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]
                if pair_quadratic.requires_grad
                else None
            )
            quadratic = quadratic + pair_quadratic.detach()
            if pair_gradient is not None:
                gradient = gradient + pair_gradient.detach()
    return ContractedLocalMetricForce(
        energy=-0.5 * quadratic,
        force=0.5 * gradient,
    )


def contracted_local_correction_metric_force_from_package(
    basis,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
    package: CompactCoulombTablePackage,
    *,
    cell: torch.Tensor | None = None,
) -> ContractedLocalMetricForce:
    """Contract the canonical local-correction tables and their exact VJP.

    This is the force counterpart of
    :func:`assemble_dense_local_correction_metric_from_package`.  Evaluating
    the Hermite table inside the geometry graph ensures that radial and
    rotational derivatives come from the same interpolant as the metric used
    by the auxiliary solve.
    """

    if not centers.requires_grad:
        raise ValueError("metric-force centers must require gradients")
    if coefficients.requires_grad:
        raise ValueError("stationary metric coefficients must be detached")
    if coefficients.shape != (basis.naux,):
        raise ValueError("metric coefficient dimension disagrees with basis")
    if len(package.shell_type) != len(basis.shells):
        raise ValueError("table package and compact basis shell counts disagree")

    translation_cache = {}

    def translations(maximum):
        if cell is None:
            return centers.new_zeros(1, 3)
        key = float(maximum)
        if key not in translation_cache:
            minimum_lattice_length = torch.linalg.svdvals(cell).min()
            extent = int(torch.ceil(maximum / minimum_lattice_length).item()) + 1
            integer = torch.tensor(
                list(itertools.product(range(-extent, extent + 1), repeat=3)),
                dtype=centers.dtype,
                device=centers.device,
            )
            translation_cache[key] = integer @ cell
        return translation_cache[key]

    quadratic = centers.new_zeros(())
    gradient = torch.zeros_like(centers)
    for shell_i, left_shell in enumerate(basis.shells):
        left = coefficients[
            left_shell.auxiliary_start : left_shell.auxiliary_stop
        ]
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            right = coefficients[
                right_shell.auxiliary_start : right_shell.auxiliary_stop
            ]
            table, reverse = package.lookup(
                package.shell_type[shell_i], package.shell_type[shell_j]
            )
            base = centers[right_shell.atom] - centers[left_shell.atom]
            displacements = base[None] + translations(table.maximum_radius)
            inside = (
                torch.linalg.vector_norm(displacements, dim=-1)
                <= table.maximum_radius
            )
            displacements = displacements[inside]
            if len(displacements):
                block, _ = evaluate_compact_coulomb_pair_table(
                    table, -displacements if reverse else displacements
                )
                if reverse:
                    block = block.mT
                block = block.sum(dim=0)
            else:
                block = centers.new_zeros(left.numel(), right.numel())
            multiplicity = 1.0 if shell_i == shell_j else 2.0
            pair_quadratic = multiplicity * torch.dot(left, block @ right)
            pair_gradient = (
                torch.autograd.grad(
                    pair_quadratic,
                    centers,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]
                if pair_quadratic.requires_grad
                else None
            )
            quadratic = quadratic + pair_quadratic.detach()
            if pair_gradient is not None:
                gradient = gradient + pair_gradient.detach()
    return ContractedLocalMetricForce(
        energy=-0.5 * quadratic,
        force=0.5 * gradient,
    )


def contracted_metric_force_from_package_vectorized(
    basis,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
    package: CompactCoulombTablePackage,
    *,
    cell: torch.Tensor | None = None,
) -> ContractedLocalMetricForce:
    """Contract a canonical metric package through one batched sparse graph.

    The scalar is identical to the shellwise reference above, but canonical
    table interpolation and rotation are grouped by block shape.  One reverse
    through the sparse gather/scatter replaces one ``autograd.grad`` call per
    shell pair, which is the deployment path needed by stationary MD forces.
    """

    if not centers.requires_grad:
        raise ValueError("metric-force centers must require gradients")
    if coefficients.requires_grad:
        raise ValueError("stationary metric coefficients must be detached")
    sparse = compile_sparse_local_correction_metric_from_package(
        basis, centers, package, cell=cell
    )
    quadratic = torch.sum(
        coefficients[sparse.row]
        * sparse.value
        * coefficients[sparse.column]
    )
    (gradient,) = torch.autograd.grad(
        quadratic, centers, retain_graph=False, create_graph=False
    )
    return ContractedLocalMetricForce(
        energy=-0.5 * quadratic.detach(),
        force=0.5 * gradient.detach(),
    )


def assemble_dense_local_correction_metric_from_package(
    basis,
    centers: torch.Tensor,
    package: CompactCoulombTablePackage,
    *,
    cell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble canonical runtime tables with exact reverse transposes."""

    if len(package.shell_type) != len(basis.shells):
        raise ValueError("table package and compact basis shell counts disagree")
    metric = centers.new_zeros(basis.naux, basis.naux)
    translation_cache = {}

    def translations(maximum):
        if cell is None:
            return centers.new_zeros(1, 3)
        key = float(maximum)
        if key not in translation_cache:
            minimum_lattice_length = torch.linalg.svdvals(cell).min()
            extent = int(torch.ceil(maximum / minimum_lattice_length).item()) + 1
            integer = torch.tensor(
                list(itertools.product(range(-extent, extent + 1), repeat=3)),
                dtype=centers.dtype,
                device=centers.device,
            )
            translation_cache[key] = integer @ cell
        return translation_cache[key]

    for shell_i, left_shell in enumerate(basis.shells):
        for shell_j in range(shell_i + 1):
            right_shell = basis.shells[shell_j]
            table, reverse = package.lookup(
                package.shell_type[shell_i],
                package.shell_type[shell_j],
            )
            base = centers[right_shell.atom] - centers[left_shell.atom]
            block = centers.new_zeros(
                left_shell.radial_channels * left_shell.angular_channels,
                right_shell.radial_channels * right_shell.angular_channels,
            )
            displacements = base[None] + translations(table.maximum_radius)
            inside = (
                torch.linalg.vector_norm(displacements, dim=-1)
                <= table.maximum_radius
            )
            displacements = displacements[inside]
            if len(displacements):
                value, _derivative = evaluate_compact_coulomb_pair_table(
                    table,
                    -displacements if reverse else displacements,
                )
                if reverse:
                    value = value.mT
                block = value.sum(dim=0)
            row = slice(left_shell.auxiliary_start, left_shell.auxiliary_stop)
            column = slice(
                right_shell.auxiliary_start, right_shell.auxiliary_stop
            )
            metric[row, column] = block
            if shell_i != shell_j:
                metric[column, row] = block.mT
    return metric


def compile_sparse_local_correction_metric_from_package(
    basis,
    centers: torch.Tensor,
    package: CompactCoulombTablePackage,
    *,
    cell: torch.Tensor | None = None,
    absolute_threshold: float = 0.0,
) -> SparseMetricCorrection:
    """Compile the canonical local metric without a dense naux² matrix.

    Every retained shell block is assembled once per geometry. Symmetric
    reverse entries are emitted explicitly, so ``apply`` is one sparse
    gather/scatter contraction during each PCG iteration.
    """

    if absolute_threshold < 0.0:
        raise ValueError("sparse local threshold must be nonnegative")
    if len(package.shell_type) != len(basis.shells):
        raise ValueError("table package and compact basis shell counts disagree")
    translation_cache = {}

    def translations(maximum):
        if cell is None:
            return centers.new_zeros(1, 3)
        key = float(maximum)
        if key not in translation_cache:
            minimum_lattice_length = torch.linalg.svdvals(cell).min()
            extent = int(torch.ceil(maximum / minimum_lattice_length).item()) + 1
            integer = torch.tensor(
                list(itertools.product(range(-extent, extent + 1), repeat=3)),
                dtype=centers.dtype,
                device=centers.device,
            )
            translation_cache[key] = integer @ cell
        return translation_cache[key]

    rows = []
    columns = []
    values = []
    block_count = 0
    auxiliary_atom = torch.empty(
        basis.naux, dtype=torch.long, device=centers.device
    )
    for shell in basis.shells:
        auxiliary_atom[shell.auxiliary_start : shell.auxiliary_stop] = shell.atom

    def isolated_local_shell_pairs(maximum_radius: float):
        """Return unique local shell pairs from an O(N) spatial hash.

        The previous implementation formed ``torch.tril_indices(nshell)`` and
        rejected distant pairs afterward.  That retained quadratic topology
        memory and setup even though every screened table has finite support.
        This cell list discovers atom pairs first; the bounded number of shells
        on each atom is expanded only for neighboring atoms.
        """

        position = centers.detach().cpu().numpy()
        if len(position) == 0:
            empty = torch.empty(0, dtype=torch.long, device=centers.device)
            return empty, empty
        width = max(float(maximum_radius), 1.0e-12)
        cell_index = np.floor(position / width).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for atom, key_array in enumerate(cell_index):
            key = tuple(int(value) for value in key_array)
            buckets.setdefault(key, []).append(atom)
        shells_by_atom: list[list[int]] = [[] for _ in range(len(position))]
        for shell_index, shell in enumerate(basis.shells):
            shells_by_atom[int(shell.atom)].append(shell_index)
        atom_pairs = []
        neighbor_offsets = tuple(itertools.product((-1, 0, 1), repeat=3))
        radius2 = float(maximum_radius) ** 2
        for left_atom, key_array in enumerate(cell_index):
            base_key = tuple(int(value) for value in key_array)
            for offset in neighbor_offsets:
                neighbor_key = tuple(
                    base_key[axis] + offset[axis] for axis in range(3)
                )
                for right_atom in buckets.get(neighbor_key, ()):
                    if right_atom > left_atom:
                        continue
                    delta = position[right_atom] - position[left_atom]
                    if float(np.dot(delta, delta)) <= radius2:
                        atom_pairs.append((left_atom, right_atom))
        pair_i = []
        pair_j = []
        for left_atom, right_atom in atom_pairs:
            for left_shell in shells_by_atom[left_atom]:
                for right_shell in shells_by_atom[right_atom]:
                    if left_atom == right_atom and right_shell > left_shell:
                        continue
                    pair_i.append(max(left_shell, right_shell))
                    pair_j.append(min(left_shell, right_shell))
        return (
            torch.as_tensor(pair_i, dtype=torch.long, device=centers.device),
            torch.as_tensor(pair_j, dtype=torch.long, device=centers.device),
        )
    # Group geometry instances by canonical table.  Evaluating a table entails
    # interpolation plus two real-spherical rotations; launching that path once
    # per shell pair dominates setup for large repeated systems.  Canonical
    # types have fixed block shapes, so every image/pair instance in a group can
    # be evaluated in one batched call and reduced back to its shell block.
    shell_count = len(basis.shells)
    if cell is None:
        maximum_table_radius = max(
            float(table.maximum_radius) for table in package.tables.values()
        )
        triangular_i, triangular_j = isolated_local_shell_pairs(
            maximum_table_radius
        )
    else:
        # Periodic topology is replaced by a lattice-aware cell list in the
        # reciprocal-backend phase.  Preserve the existing authority until
        # that implementation supplies explicit image pairs.
        triangular_i, triangular_j = torch.tril_indices(
            shell_count, shell_count, device=centers.device
        )
    shell_types = torch.tensor(
        package.shell_type, dtype=torch.long, device=centers.device
    )
    shell_atoms = torch.tensor(
        [shell.atom for shell in basis.shells],
        dtype=torch.long,
        device=centers.device,
    )
    shell_starts = torch.tensor(
        [shell.auxiliary_start for shell in basis.shells],
        dtype=torch.long,
        device=centers.device,
    )
    triangular_type_i = shell_types[triangular_i]
    triangular_type_j = shell_types[triangular_j]
    triangular_key_low = torch.minimum(
        triangular_type_i, triangular_type_j
    )
    triangular_key_high = torch.maximum(
        triangular_type_i, triangular_type_j
    )

    topology_key = (
        id(basis),
        id(package),
        str(centers.device),
        None
        if cell is not None
        else tuple(
            zip(
                triangular_i.detach().cpu().tolist(),
                triangular_j.detach().cpu().tolist(),
                strict=True,
            )
        ),
    )
    cached_topology = _SPARSE_LOCAL_TOPOLOGY_CACHE.get(topology_key)
    topology = (
        None
        if cached_topology is None
        or cached_topology[0] is not basis
        or cached_topology[1] is not package
        else cached_topology[2]
    )
    if topology is None:
        grouped_topology = {}
        for key, table in package.tables.items():
            pair_mask = (triangular_key_low == key[0]) & (
                triangular_key_high == key[1]
            )
            pair_i = triangular_i[pair_mask]
            pair_j = triangular_j[pair_mask]
            if not len(pair_i):
                continue
            reverse_pair = shell_types[pair_i] > shell_types[pair_j]
            shape = (
                table.angular_i,
                table.angular_j,
                table.radial_i,
                table.radial_j,
            )
            grouped_topology.setdefault(shape, []).append(
                (table, pair_i, pair_j, reverse_pair)
            )
        topology = tuple(
            (shape, tuple(works))
            for shape, works in grouped_topology.items()
        )
        _SPARSE_LOCAL_TOPOLOGY_CACHE[topology_key] = (
            basis,
            package,
            topology,
        )
        _SPARSE_LOCAL_TOPOLOGY_CACHE.move_to_end(topology_key)
        while (
            len(_SPARSE_LOCAL_TOPOLOGY_CACHE)
            > _SPARSE_LOCAL_TOPOLOGY_CACHE_LIMIT
        ):
            _SPARSE_LOCAL_TOPOLOGY_CACHE.popitem(last=False)
    else:
        _SPARSE_LOCAL_TOPOLOGY_CACHE.move_to_end(topology_key)

    # Isolated deployment has exactly one displacement per shell pair.  Flatten
    # every canonical type of a common block shape into one heterogeneous
    # evaluation.  The former implementation launched geometry, interpolation
    # and rotation work once for each of ~1,600 H/C/O table types.
    if cell is None:
        for _shape, works in topology:
            active_works = []
            for table, pair_i, pair_j, reverse_pair in works:
                displacement = (
                    centers[shell_atoms[pair_j]]
                    - centers[shell_atoms[pair_i]]
                )
                active = (
                    torch.linalg.vector_norm(displacement, dim=-1)
                    <= table.maximum_radius
                )
                if bool(active.any()):
                    active_works.append(
                        (
                            table,
                            pair_i[active],
                            pair_j[active],
                            reverse_pair[active],
                        )
                    )
            if not active_works:
                continue
            tables = tuple(work[0] for work in active_works)
            counts = torch.tensor(
                [len(work[1]) for work in active_works],
                dtype=torch.long,
                device=centers.device,
            )
            pair_i = torch.cat([work[1] for work in active_works])
            pair_j = torch.cat([work[2] for work in active_works])
            reverse_pair = torch.cat([work[3] for work in active_works])
            table_index = torch.repeat_interleave(
                torch.arange(len(active_works), device=centers.device), counts
            )
            displacement = (
                centers[shell_atoms[pair_j]] - centers[shell_atoms[pair_i]]
            )
            canonical_displacement = torch.where(
                reverse_pair[:, None], -displacement, displacement
            )
            blocks = _evaluate_heterogeneous_compact_coulomb_tables(
                tables, table_index, canonical_displacement
            )
            for reverse in (False, True):
                orientation = reverse_pair == reverse
                if not bool(orientation.any()):
                    continue
                oriented_i = pair_i[orientation]
                oriented_j = pair_j[orientation]
                oriented_blocks = blocks[orientation]
                if reverse:
                    oriented_blocks = oriented_blocks.mT
                diagonal_block = oriented_i == oriented_j
                if bool(diagonal_block.any()):
                    oriented_blocks = oriented_blocks.clone()
                    diagonal_values = oriented_blocks[diagonal_block]
                    oriented_blocks[diagonal_block] = 0.5 * (
                        diagonal_values + diagonal_values.mT
                    )
                local_block, local_row, local_column = torch.nonzero(
                    oriented_blocks.abs() > absolute_threshold, as_tuple=True
                )
                if not len(local_block):
                    continue
                global_row = (
                    local_row + shell_starts[oriented_i[local_block]]
                )
                global_column = (
                    local_column + shell_starts[oriented_j[local_block]]
                )
                retained = oriented_blocks[
                    local_block, local_row, local_column
                ]
                rows.append(global_row)
                columns.append(global_column)
                values.append(retained)
                off_diagonal = oriented_i[local_block] != oriented_j[local_block]
                if bool(off_diagonal.any()):
                    rows.append(global_column[off_diagonal])
                    columns.append(global_row[off_diagonal])
                    values.append(retained[off_diagonal])
                block_count += int(torch.unique(local_block).numel())
        if rows:
            row = torch.cat(rows)
            column = torch.cat(columns)
            value = torch.cat(values)
        else:
            row = torch.empty(0, dtype=torch.long, device=centers.device)
            column = row.clone()
            value = centers.new_empty(0)
        diagonal = centers.new_zeros(basis.naux)
        diagonal_entries = row == column
        diagonal.index_add_(0, row[diagonal_entries], value[diagonal_entries])
        return SparseMetricCorrection(
            row=row,
            column=column,
            value=value,
            naux=basis.naux,
            diagonal=diagonal,
            block_count=block_count,
            auxiliary_atom=auxiliary_atom,
        )

    shape_groups = {}
    for _shape, topology_works in topology:
        for table, pair_i, pair_j, reverse_pair in topology_works:
            base = centers[shell_atoms[pair_j]] - centers[shell_atoms[pair_i]]
            image_translations = translations(table.maximum_radius)
            all_displacements = (
                base[:, None, :] + image_translations[None, :, :]
            )
            inside = (
                torch.linalg.vector_norm(all_displacements, dim=-1)
                <= table.maximum_radius
            )
            active_pair, active_image = torch.nonzero(inside, as_tuple=True)
            if not len(active_pair):
                continue
            displacements = all_displacements[active_pair, active_image]
            reverse_active = reverse_pair[active_pair]
            canonical_displacements = torch.where(
                reverse_active[:, None], -displacements, displacements
            )
            shape = (
                table.angular_i,
                table.angular_j,
                table.radial_i,
                table.radial_j,
            )
            shape_groups.setdefault(shape, []).append(
                (
                    table,
                    pair_i,
                    pair_j,
                    reverse_pair,
                    active_pair,
                    canonical_displacements,
                )
            )

    for works in shape_groups.values():
        tables = tuple(work[0] for work in works)
        counts = [len(work[-1]) for work in works]
        table_index = torch.repeat_interleave(
            torch.arange(len(works), device=centers.device),
            torch.tensor(counts, device=centers.device),
        )
        all_blocks = _evaluate_heterogeneous_compact_coulomb_tables(
            tables,
            table_index,
            torch.cat([work[-1] for work in works], dim=0),
        )
        offset = 0
        for work, count in zip(works, counts, strict=True):
            (
                _table,
                pair_i,
                pair_j,
                reverse_pair,
                active_pair,
                _canonical_displacements,
            ) = work
            batched_blocks = all_blocks[offset : offset + count]
            offset += count
            # Sum periodic images belonging to the same shell pair before
            # emitting sparse matrix entries.
            unique_active_pair, inverse_pair = torch.unique(
                active_pair, sorted=True, return_inverse=True
            )
            canonical_blocks = batched_blocks.new_zeros(
                (len(unique_active_pair),) + batched_blocks.shape[1:]
            )
            canonical_blocks.index_add_(0, inverse_pair, batched_blocks)
            active_i = pair_i[unique_active_pair]
            active_j = pair_j[unique_active_pair]
            active_reverse = reverse_pair[unique_active_pair]
            for reverse in (False, True):
                orientation = active_reverse == reverse
                if not bool(orientation.any()):
                    continue
                oriented_i = active_i[orientation]
                oriented_j = active_j[orientation]
                oriented_blocks = canonical_blocks[orientation]
                if reverse:
                    oriented_blocks = oriented_blocks.mT
                diagonal_block = oriented_i == oriented_j
                if bool(diagonal_block.any()):
                    diagonal_values = oriented_blocks[diagonal_block]
                    oriented_blocks = oriented_blocks.clone()
                    oriented_blocks[diagonal_block] = 0.5 * (
                        diagonal_values + diagonal_values.mT
                    )
                local_block, local_row, local_column = torch.nonzero(
                    oriented_blocks.abs() > absolute_threshold, as_tuple=True
                )
                if not len(local_block):
                    continue
                global_row = (
                    local_row + shell_starts[oriented_i[local_block]]
                )
                global_column = (
                    local_column + shell_starts[oriented_j[local_block]]
                )
                retained = oriented_blocks[
                    local_block, local_row, local_column
                ]
                rows.append(global_row)
                columns.append(global_column)
                values.append(retained)
                off_diagonal = (
                    oriented_i[local_block] != oriented_j[local_block]
                )
                if bool(off_diagonal.any()):
                    rows.append(global_column[off_diagonal])
                    columns.append(global_row[off_diagonal])
                    values.append(retained[off_diagonal])
                block_count += int(torch.unique(local_block).numel())
    if rows:
        row = torch.cat(rows)
        column = torch.cat(columns)
        value = torch.cat(values)
    else:
        row = torch.empty(0, dtype=torch.long, device=centers.device)
        column = row.clone()
        value = centers.new_empty(0)
    diagonal = centers.new_zeros(basis.naux)
    diagonal_entries = row == column
    diagonal.index_add_(
        0, row[diagonal_entries], value[diagonal_entries]
    )
    return SparseMetricCorrection(
        row=row,
        column=column,
        value=value,
        naux=basis.naux,
        diagonal=diagonal,
        block_count=block_count,
        auxiliary_atom=auxiliary_atom,
    )
