"""Matrix-free compact-near plus exact-multipole auxiliary potentials."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math

import torch

from model.nao.solid_harmonics import real_spherical_harmonics


@dataclass(frozen=True)
class CompactMultipoleShell:
    atom: int
    angular: int
    spacing: float
    cutoff: float
    total_coefficients: torch.Tensor  # interval, radial, cubic coefficient
    near_coefficients: torch.Tensor  # interval, radial, cubic coefficient
    moments: torch.Tensor  # radial
    auxiliary_start: int
    density_coefficients: torch.Tensor | None = None

    @property
    def radial_channels(self) -> int:
        return int(self.moments.numel())

    @property
    def angular_channels(self) -> int:
        return 2 * self.angular + 1

    @property
    def auxiliary_stop(self) -> int:
        return self.auxiliary_start + self.radial_channels * self.angular_channels


@dataclass(frozen=True)
class CompactMultipoleBasis:
    shells: tuple[CompactMultipoleShell, ...]
    naux: int


@dataclass(frozen=True)
class FactorizedRIJResult:
    energy: torch.Tensor
    coulomb: torch.Tensor
    density: torch.Tensor
    auxiliary_rhs: torch.Tensor
    auxiliary_coefficients: torch.Tensor
    hartree_potential: torch.Tensor


@dataclass(frozen=True)
class AuxiliaryLocalityStatistics:
    points: int
    auxiliary_functions: int
    radial_shells: int
    far_field_rank: int
    dense_potential_entries: int
    near_point_shell_pairs: int
    near_pair_fraction: float
    near_point_auxiliary_entries: int
    near_auxiliary_fraction: float


@dataclass(frozen=True)
class MultipoleExecutionGroup:
    angular: int
    atoms: torch.Tensor
    auxiliary_starts: torch.Tensor
    total_coefficients: torch.Tensor
    near_coefficients: torch.Tensor
    moments: torch.Tensor
    spacing: float
    cutoff: float
    far_regularization_radius: float

    @property
    def radial_channels(self) -> int:
        return int(self.moments.numel())

    @property
    def angular_channels(self) -> int:
        return 2 * self.angular + 1


@dataclass(frozen=True)
class MultipoleExecutionPlan:
    groups: tuple[MultipoleExecutionGroup, ...]
    naux: int


def _cubic_hermite(
    values: torch.Tensor,
    derivatives: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    y0 = values[:-1]
    y1 = values[1:]
    d0 = derivatives[:-1] * spacing
    d1 = derivatives[1:] * spacing
    return torch.stack(
        (
            y0,
            d0,
            -3.0 * y0 + 3.0 * y1 - 2.0 * d0 - d1,
            2.0 * y0 - 2.0 * y1 + d0 + d1,
        ),
        dim=-1,
    )


def compile_compact_multipole_shell(
    *,
    atom: int,
    angular: int,
    radial_density: torch.Tensor,
    spacing: float,
    auxiliary_start: int,
    output_spacing: float | None = None,
) -> CompactMultipoleShell:
    """Solve the radial Poisson equation and compile its compact correction."""

    if radial_density.ndim == 1:
        radial_density = radial_density[:, None]
    if radial_density.ndim != 2 or radial_density.shape[0] < 3:
        raise ValueError("radial_density must have shape (samples, radial)")
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    samples = radial_density.shape[0]
    radius = torch.arange(
        samples,
        dtype=radial_density.dtype,
        device=radial_density.device,
    ) * float(spacing)
    cutoff = float((samples - 1) * spacing)
    prefactor = 4.0 * math.pi / (2 * angular + 1)

    inner_integrand = radius[:, None].pow(angular + 2) * radial_density
    outer_power = 1 - angular
    safe_radius = radius.clone()
    safe_radius[0] = 1.0
    outer_integrand = safe_radius[:, None].pow(outer_power) * radial_density
    if outer_power < 0:
        outer_integrand[0] = 0.0

    inner = torch.zeros_like(radial_density)
    inner[1:] = torch.cumsum(
        0.5 * spacing * (inner_integrand[:-1] + inner_integrand[1:]),
        dim=0,
    )
    outer = torch.zeros_like(radial_density)
    outer[:-1] = torch.flip(
        torch.cumsum(
            torch.flip(
                0.5 * spacing * (outer_integrand[:-1] + outer_integrand[1:]),
                dims=(0,),
            ),
            dim=0,
        ),
        dims=(0,),
    )
    moments = prefactor * inner[-1]
    inverse_power = torch.where(
        radius > 0.0,
        radius.pow(-(angular + 1)),
        torch.zeros_like(radius),
    )
    total = prefactor * (inverse_power[:, None] * inner + radius[:, None].pow(angular) * outer)
    if angular == 0:
        total[0] = prefactor * outer[0]
    far = inverse_power[:, None] * moments
    near = total - far
    # The raw multipole is singular at the center and cancels analytically.
    # Store the finite total at r=0; runtime never evaluates the split there.
    near[0] = total[0]
    near[-1] = 0.0

    runtime_spacing = float(output_spacing or spacing)
    ratio = runtime_spacing / spacing
    stride = int(round(ratio))
    if stride < 1 or abs(ratio - stride) > 1e-8:
        raise ValueError("output_spacing must be an integer multiple of spacing")
    if stride > 1:
        indices = torch.arange(0, samples, stride, device=radial_density.device)
        if int(indices[-1]) != samples - 1:
            indices = torch.cat((indices, indices.new_tensor([samples - 1])))
        total = total[indices]
        near = near[indices]
        radial_density = radial_density[indices]
        # The compiler arranges an exact multiple in production. Reject a
        # shortened final interval rather than silently changing interpolation.
        if total.shape[0] != (samples - 1) // stride + 1:
            raise ValueError("radial sample count does not align to output table")
    total_derivative = torch.gradient(total, spacing=runtime_spacing, dim=0)[0]
    near_derivative = torch.gradient(near, spacing=runtime_spacing, dim=0)[0]
    density_derivative = torch.gradient(radial_density, spacing=runtime_spacing, dim=0)[0]
    return CompactMultipoleShell(
        atom=int(atom),
        angular=int(angular),
        spacing=runtime_spacing,
        cutoff=cutoff,
        total_coefficients=_cubic_hermite(total, total_derivative, runtime_spacing),
        near_coefficients=_cubic_hermite(near, near_derivative, runtime_spacing),
        moments=moments,
        auxiliary_start=int(auxiliary_start),
        density_coefficients=_cubic_hermite(radial_density, density_derivative, runtime_spacing),
    )


def compact_multipole_basis(
    shells: tuple[CompactMultipoleShell, ...] | list[CompactMultipoleShell],
) -> CompactMultipoleBasis:
    ordered = tuple(shells)
    expected = 0
    for shell in ordered:
        if shell.auxiliary_start != expected:
            raise ValueError("auxiliary shell offsets must be contiguous")
        expected = shell.auxiliary_stop
    return CompactMultipoleBasis(shells=ordered, naux=expected)


def compile_pyscf_auxiliary_multipoles(
    auxiliary_molecule,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    spacing: float = 0.01,
    relative_amplitude: float = 1.0e-7,
    maximum_radius: float = 18.0,
    integration_spacing: float = 0.001,
) -> CompactMultipoleBasis:
    """Compile compact PySCF auxiliary shells in exact AO ordering."""

    from model.nao.compact import (
        derive_shell_cutoffs,
        smooth_compact_envelope,
    )
    from model.grids.ao import extract_basis

    gaussian_basis = extract_basis(auxiliary_molecule, dtype=dtype, device=device)
    cutoffs, widths = derive_shell_cutoffs(
        gaussian_basis,
        relative_amplitude=relative_amplitude,
        maximum_radius=maximum_radius,
        scan_spacing=min(spacing, 0.004),
    )
    ao_locations = auxiliary_molecule.ao_loc_nr()
    shells = []
    templates: dict[tuple, CompactMultipoleShell] = {}
    for index, shell in enumerate(gaussian_basis.shells):
        integration_spacing = min(float(integration_spacing), float(spacing))
        runtime_intervals = max(2, int(math.ceil(float(cutoffs[index]) / spacing)))
        fingerprint = (
            shell.angular,
            runtime_intervals,
            float(widths[index]),
            hashlib.sha1(
                shell.exps.detach().cpu().numpy().tobytes()
                + shell.coeffs.detach().cpu().numpy().tobytes()
            ).hexdigest(),
        )
        if fingerprint in templates:
            compiled = replace(
                templates[fingerprint],
                atom=shell.ia,
                auxiliary_start=int(ao_locations[index]),
            )
            if compiled.auxiliary_stop != int(ao_locations[index + 1]):
                raise RuntimeError("compiled auxiliary AO ordering disagrees")
            shells.append(compiled)
            continue
        intervals_per_runtime = max(1, int(round(spacing / integration_spacing)))
        integration_spacing = spacing / intervals_per_runtime
        intervals = runtime_intervals * intervals_per_runtime
        radius = torch.arange(
            intervals + 1,
            dtype=dtype,
            device=device,
        ) * float(integration_spacing)
        cutoff = radius[-1]
        envelope, _derivative = smooth_compact_envelope(
            radius, cutoff, widths[index].clamp_max(cutoff)
        )
        gaussian = torch.exp(-radius[:, None].square() * shell.exps[None])
        raw = torch.einsum("gp,pa->ga", gaussian, shell.coeffs)
        radial_density = raw * radius[:, None].pow(shell.angular) * envelope[:, None]
        templates[fingerprint] = compile_compact_multipole_shell(
            atom=shell.ia,
            angular=shell.angular,
            radial_density=radial_density,
            spacing=integration_spacing,
            auxiliary_start=int(ao_locations[index]),
            output_spacing=spacing,
        )
        compiled = replace(
            templates[fingerprint],
            atom=shell.ia,
            auxiliary_start=int(ao_locations[index]),
        )
        if compiled.auxiliary_stop != int(ao_locations[index + 1]):
            raise RuntimeError("compiled auxiliary AO ordering disagrees")
        shells.append(compiled)
    return compact_multipole_basis(shells)


def auxiliary_locality_statistics(
    basis: CompactMultipoleBasis,
    points: torch.Tensor,
    centers: torch.Tensor,
) -> AuxiliaryLocalityStatistics:
    """Count exact near work and the compressed global multipole rank."""

    near_pairs = 0
    near_auxiliary_entries = 0
    far_channels = set()
    for shell in basis.shells:
        radius = torch.linalg.vector_norm(points - centers[shell.atom], dim=-1)
        active = int((radius < shell.cutoff).sum())
        near_pairs += active
        near_auxiliary_entries += active * (shell.radial_channels * shell.angular_channels)
        far_channels.add((shell.atom, shell.angular))
    far_rank = sum(2 * angular + 1 for _atom, angular in far_channels)
    dense = int(points.shape[0]) * basis.naux
    return AuxiliaryLocalityStatistics(
        points=int(points.shape[0]),
        auxiliary_functions=basis.naux,
        radial_shells=len(basis.shells),
        far_field_rank=far_rank,
        dense_potential_entries=dense,
        near_point_shell_pairs=near_pairs,
        near_pair_fraction=near_pairs / max(1, int(points.shape[0]) * len(basis.shells)),
        near_point_auxiliary_entries=near_auxiliary_entries,
        near_auxiliary_fraction=near_auxiliary_entries / max(1, dense),
    )


def compile_multipole_execution_plan(
    basis: CompactMultipoleBasis,
) -> MultipoleExecutionPlan:
    """Group repeated element/shell tables for batched GPU execution."""

    grouped: dict[tuple, list[CompactMultipoleShell]] = {}
    for shell in basis.shells:
        payload = shell.near_coefficients.detach().cpu().numpy().tobytes()
        digest = hashlib.sha1(payload).hexdigest()
        key = (
            shell.angular,
            shell.spacing,
            shell.cutoff,
            tuple(shell.near_coefficients.shape),
            digest,
        )
        grouped.setdefault(key, []).append(shell)
    groups = []
    for shells in grouped.values():
        reference = shells[0]
        groups.append(
            MultipoleExecutionGroup(
                angular=reference.angular,
                atoms=torch.tensor(
                    [shell.atom for shell in shells],
                    dtype=torch.long,
                    device=reference.moments.device,
                ),
                auxiliary_starts=torch.tensor(
                    [shell.auxiliary_start for shell in shells],
                    dtype=torch.long,
                    device=reference.moments.device,
                ),
                total_coefficients=reference.total_coefficients,
                near_coefficients=reference.near_coefficients,
                moments=reference.moments,
                spacing=reference.spacing,
                cutoff=reference.cutoff,
                far_regularization_radius=reference.cutoff,
            )
        )
    minimum_radius: dict[tuple, float] = {}
    for group in groups:
        key = (group.angular, tuple(group.atoms.detach().cpu().tolist()))
        minimum_radius[key] = min(minimum_radius.get(key, math.inf), group.cutoff)
    groups = [
        replace(
            group,
            far_regularization_radius=minimum_radius[
                (
                    group.angular,
                    tuple(group.atoms.detach().cpu().tolist()),
                )
            ],
        )
        for group in groups
    ]
    return MultipoleExecutionPlan(groups=tuple(groups), naux=basis.naux)


def _interpolate(
    coefficients: torch.Tensor,
    radius: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    scaled = radius / spacing
    interval = torch.floor(scaled).long().clamp(0, coefficients.shape[0] - 1)
    coordinate = (scaled - interval).clamp(0.0, 1.0)
    a0, a1, a2, a3 = coefficients[interval].unbind(-1)
    t = coordinate[..., None]
    return a0 + t * (a1 + t * (a2 + t * a3))


def _shell_geometry(
    points: torch.Tensor,
    centers: torch.Tensor,
    shell: CompactMultipoleShell,
):
    displacement = points - centers[shell.atom]
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    harmonics = real_spherical_harmonics(shell.angular, displacement)
    return radius, harmonics


def _regularized_far_radial(
    radius: torch.Tensor,
    angular: int,
    regularization_radius: float,
) -> torch.Tensor:
    """C2 regular continuation equal to ``r^(-l-1)`` outside ``r_c``."""

    cutoff = float(regularization_radius)
    transition_start = 0.5 * cutoff
    inner = radius.pow(angular) / cutoff ** (2 * angular + 1)
    outer = radius.clamp_min(1e-30).pow(-(angular + 1))
    coordinate = ((radius - transition_start) / (cutoff - transition_start)).clamp(0.0, 1.0)
    smooth = 6.0 * coordinate.pow(5) - 15.0 * coordinate.pow(4) + 10.0 * coordinate.pow(3)
    return (1.0 - smooth) * inner + smooth * outer


def project_factorized_auxiliary(
    basis: CompactMultipoleBasis,
    points: torch.Tensor,
    centers: torch.Tensor,
    weighted_density: torch.Tensor,
    execution_plan: MultipoleExecutionPlan | None = None,
) -> torch.Tensor:
    """Apply ``Q.T`` without constructing point-by-auxiliary values."""

    if execution_plan is not None:
        return _project_factorized_grouped(execution_plan, points, centers, weighted_density)
    result = weighted_density.new_zeros(basis.naux)
    far_cache: dict[tuple[int, int], torch.Tensor] = {}
    geometry: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    regularization = {
        key: min(shell.cutoff for shell in basis.shells if (shell.atom, shell.angular) == key)
        for key in {(shell.atom, shell.angular) for shell in basis.shells}
    }
    for shell in basis.shells:
        key = (shell.atom, shell.angular)
        if key not in geometry:
            geometry[key] = _shell_geometry(points, centers, shell)
        radius, harmonics = geometry[key]
        if key not in far_cache:
            inverse = _regularized_far_radial(radius, shell.angular, regularization[key])
            far_cache[key] = torch.einsum("g,gm->m", weighted_density * inverse, harmonics)
        far = shell.moments[:, None] * far_cache[key][None]
        local = radius < shell.cutoff
        total_radial = _interpolate(
            shell.total_coefficients,
            radius[local],
            shell.spacing,
        )
        far_radial = _regularized_far_radial(radius[local], shell.angular, regularization[key])
        near_radial = total_radial - far_radial[:, None] * shell.moments[None]
        near = torch.einsum(
            "g,ga,gm->am",
            weighted_density[local],
            near_radial,
            harmonics[local],
        )
        result[shell.auxiliary_start : shell.auxiliary_stop] = (far + near).reshape(-1)
    return result


def reconstruct_factorized_auxiliary(
    basis: CompactMultipoleBasis,
    points: torch.Tensor,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
    execution_plan: MultipoleExecutionPlan | None = None,
) -> torch.Tensor:
    """Apply ``Q`` using compressed far multipoles and local corrections."""

    if coefficients.shape != (basis.naux,):
        raise ValueError("auxiliary coefficient dimensions disagree")
    if execution_plan is not None:
        return _reconstruct_factorized_grouped(execution_plan, points, centers, coefficients)
    potential = points.new_zeros(points.shape[0])
    far_coefficients: dict[tuple[int, int], torch.Tensor] = {}
    geometry: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    regularization = {
        key: min(shell.cutoff for shell in basis.shells if (shell.atom, shell.angular) == key)
        for key in {(shell.atom, shell.angular) for shell in basis.shells}
    }
    for shell in basis.shells:
        key = (shell.atom, shell.angular)
        if key not in geometry:
            geometry[key] = _shell_geometry(points, centers, shell)
            far_coefficients[key] = coefficients.new_zeros(shell.angular_channels)
        shell_coefficients = coefficients[shell.auxiliary_start : shell.auxiliary_stop].reshape(
            shell.radial_channels, shell.angular_channels
        )
        far_coefficients[key] = far_coefficients[key] + torch.einsum(
            "a,am->m", shell.moments, shell_coefficients
        )
        radius, harmonics = geometry[key]
        local = radius < shell.cutoff
        total_radial = _interpolate(
            shell.total_coefficients,
            radius[local],
            shell.spacing,
        )
        far_radial = _regularized_far_radial(radius[local], shell.angular, regularization[key])
        near_radial = total_radial - far_radial[:, None] * shell.moments[None]
        potential[local] += torch.einsum(
            "ga,gm,am->g",
            near_radial,
            harmonics[local],
            shell_coefficients,
        )
    for key, angular_coefficients in far_coefficients.items():
        radius, harmonics = geometry[key]
        inverse = _regularized_far_radial(radius, key[1], regularization[key])
        potential += inverse * torch.einsum("gm,m->g", harmonics, angular_coefficients)
    return potential


def _group_geometry(
    group: MultipoleExecutionGroup,
    points: torch.Tensor,
    centers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    displacement = points[:, None, :] - centers[group.atoms][None, :, :]
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    harmonics = real_spherical_harmonics(group.angular, displacement)
    return radius, harmonics


def _group_auxiliary_indices(
    group: MultipoleExecutionGroup,
) -> torch.Tensor:
    local = torch.arange(
        group.radial_channels * group.angular_channels,
        device=group.auxiliary_starts.device,
    )
    return group.auxiliary_starts[:, None] + local[None, :]


def _project_factorized_grouped(
    plan: MultipoleExecutionPlan,
    points: torch.Tensor,
    centers: torch.Tensor,
    weighted_density: torch.Tensor,
) -> torch.Tensor:
    result = weighted_density.new_zeros(plan.naux)
    far_cache: dict[tuple, torch.Tensor] = {}
    for group in plan.groups:
        radius, harmonics = _group_geometry(group, points, centers)
        atom_key = (
            group.angular,
            tuple(group.atoms.detach().cpu().tolist()),
        )
        if atom_key not in far_cache:
            inverse = _regularized_far_radial(
                radius,
                group.angular,
                group.far_regularization_radius,
            )
            far_cache[atom_key] = torch.einsum(
                "g,gk,gkm->km",
                weighted_density,
                inverse,
                harmonics,
            )
        local = radius < group.cutoff
        total_radial = _interpolate(group.total_coefficients, radius, group.spacing)
        far_radial = _regularized_far_radial(
            radius,
            group.angular,
            group.far_regularization_radius,
        )
        near_radial = (total_radial - far_radial[..., None] * group.moments) * local[..., None]
        near = torch.einsum(
            "g,gka,gkm->kam",
            weighted_density,
            near_radial,
            harmonics,
        )
        far = group.moments[None, :, None] * far_cache[atom_key][:, None, :]
        result[_group_auxiliary_indices(group)] = (near + far).reshape(len(group.atoms), -1)
    return result


def _reconstruct_factorized_grouped(
    plan: MultipoleExecutionPlan,
    points: torch.Tensor,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    potential = points.new_zeros(points.shape[0])
    far_coefficients: dict[tuple, torch.Tensor] = {}
    far_geometry: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    for group in plan.groups:
        radius, harmonics = _group_geometry(group, points, centers)
        shell_coefficients = coefficients[_group_auxiliary_indices(group)].reshape(
            len(group.atoms),
            group.radial_channels,
            group.angular_channels,
        )
        local = radius < group.cutoff
        total_radial = _interpolate(group.total_coefficients, radius, group.spacing)
        far_radial = _regularized_far_radial(
            radius,
            group.angular,
            group.far_regularization_radius,
        )
        near_radial = (total_radial - far_radial[..., None] * group.moments) * local[..., None]
        potential += torch.einsum(
            "gka,gkm,kam->g",
            near_radial,
            harmonics,
            shell_coefficients,
        )
        atom_key = (
            group.angular,
            tuple(group.atoms.detach().cpu().tolist()),
        )
        compressed = torch.einsum("a,kam->km", group.moments, shell_coefficients)
        if atom_key in far_coefficients:
            far_coefficients[atom_key] = far_coefficients[atom_key] + compressed
        else:
            far_coefficients[atom_key] = compressed
            far_geometry[atom_key] = (radius, harmonics)
    for key, angular_coefficients in far_coefficients.items():
        radius, harmonics = far_geometry[key]
        inverse = _regularized_far_radial(
            radius,
            key[0],
            min(
                group.far_regularization_radius
                for group in plan.groups
                if (
                    group.angular,
                    tuple(group.atoms.detach().cpu().tolist()),
                )
                == key
            ),
        )
        potential += torch.einsum("gk,gkm,km->g", inverse, harmonics, angular_coefficients)
    return potential


def project_compact_auxiliary_correction(
    plan: MultipoleExecutionPlan,
    points: torch.Tensor,
    centers: torch.Tensor,
    weighted_density: torch.Tensor,
) -> torch.Tensor:
    """Apply only the strictly compact compensation correction transpose."""

    result = weighted_density.new_zeros(plan.naux)
    for group in plan.groups:
        radius, harmonics = _group_geometry(group, points, centers)
        local = radius < group.cutoff
        total_radial = _interpolate(group.total_coefficients, radius, group.spacing)
        far_radial = _regularized_far_radial(
            radius,
            group.angular,
            group.far_regularization_radius,
        )
        near_radial = (total_radial - far_radial[..., None] * group.moments) * local[..., None]
        near = torch.einsum(
            "g,gka,gkm->kam",
            weighted_density,
            near_radial,
            harmonics,
        )
        result[_group_auxiliary_indices(group)] = near.reshape(len(group.atoms), -1)
    return result


def reconstruct_compact_auxiliary_correction(
    plan: MultipoleExecutionPlan,
    points: torch.Tensor,
    centers: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    """Apply only the strictly compact compensation correction."""

    if coefficients.shape != (plan.naux,):
        raise ValueError("auxiliary coefficient dimensions disagree")
    potential = points.new_zeros(points.shape[0])
    for group in plan.groups:
        radius, harmonics = _group_geometry(group, points, centers)
        shell_coefficients = coefficients[_group_auxiliary_indices(group)].reshape(
            len(group.atoms),
            group.radial_channels,
            group.angular_channels,
        )
        local = radius < group.cutoff
        total_radial = _interpolate(group.total_coefficients, radius, group.spacing)
        far_radial = _regularized_far_radial(
            radius,
            group.angular,
            group.far_regularization_radius,
        )
        near_radial = (total_radial - far_radial[..., None] * group.moments) * local[..., None]
        potential += torch.einsum(
            "gka,gkm,kam->g",
            near_radial,
            harmonics,
            shell_coefficients,
        )
    return potential


def build_factorized_grid_rij(
    density_matrix: torch.Tensor,
    ao_values: torch.Tensor,
    points: torch.Tensor,
    centers: torch.Tensor,
    weights: torch.Tensor,
    basis: CompactMultipoleBasis,
    metric_cholesky: torch.Tensor,
) -> FactorizedRIJResult:
    """Complete variational RI-J chain using the matrix-free Q operators."""

    from model.nao.grid_contracted_rij import (
        backproject_hartree_matrix,
        grid_density,
        solve_auxiliary_metric,
    )

    density = grid_density(ao_values, density_matrix)
    rhs = project_factorized_auxiliary(basis, points, centers, weights * density)
    coefficients = solve_auxiliary_metric(metric_cholesky, rhs)
    potential = reconstruct_factorized_auxiliary(basis, points, centers, coefficients)
    coulomb = backproject_hartree_matrix(ao_values, potential, weights)
    energy = 0.5 * torch.dot(rhs, coefficients)
    return FactorizedRIJResult(
        energy=energy,
        coulomb=coulomb,
        density=density,
        auxiliary_rhs=rhs,
        auxiliary_coefficients=coefficients,
        hartree_potential=potential,
    )
