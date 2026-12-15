"""Sparse shell-pair metric correction for Gaussian compensation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from pyscf import gto

from model.nao.compensation import GaussianCompensationModel
from model.nao.multipole_auxiliary import (
    CompactMultipoleBasis,
    compile_pyscf_auxiliary_multipoles,
)


_COMPACT_TO_COMPENSATION_CACHE = {}


def _compensation_cache_key(auxiliary_molecule, compact_basis, model):
    # These three objects are immutable trajectory-context objects.  Identity
    # avoids rebuilding a large content key (and synchronizing CUDA moments)
    # on every MD frame.
    return id(auxiliary_molecule), id(compact_basis), id(model)


@dataclass(frozen=True)
class SparseMetricCorrection:
    row: torch.Tensor
    column: torch.Tensor
    value: torch.Tensor
    naux: int
    diagonal: torch.Tensor
    block_count: int
    total_frobenius: float | None = None
    discarded_frobenius: float | None = None
    auxiliary_atom: torch.Tensor | None = None
    reference_value: torch.Tensor | None = None

    def apply(self, coefficients: torch.Tensor) -> torch.Tensor:
        result = coefficients.new_zeros(self.naux)
        result.index_add_(0, self.row, self.value * coefficients[self.column])
        return result

    def apply_batch(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.ndim != 2 or coefficients.shape[-1] != self.naux:
            raise ValueError(
                "batched sparse-metric inputs must have shape (batch, naux)"
            )
        result = coefficients.new_zeros(coefficients.shape)
        result.scatter_add_(
            1,
            self.row[None].expand(coefficients.shape[0], -1),
            self.value[None] * coefficients[:, self.column],
        )
        return result

    def dense(self) -> torch.Tensor:
        matrix = self.value.new_zeros(self.naux, self.naux)
        matrix.index_put_(
            (self.row, self.column), self.value, accumulate=True
        )
        return matrix


@dataclass(frozen=True)
class OnsiteMetricPreconditioner:
    indices: tuple[torch.Tensor, ...]
    inverse_blocks: tuple[torch.Tensor, ...]
    removed_modes: int

    def apply(self, vector: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(vector)
        for indices, inverse in zip(self.indices, self.inverse_blocks, strict=True):
            result[indices] = inverse @ vector[indices]
        return result


def _compact_to_compensation_map(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
):
    """Return the unit-moment compensation molecule and compact AO map.

    This is the small dense deployment representation of the smooth global
    metric.  Radial multiplicity is compressed into one compensation channel
    per atom and angular momentum; no translated-density quadrature is used.
    """

    key = _compensation_cache_key(auxiliary_molecule, compact_basis, model)
    cached = _COMPACT_TO_COMPENSATION_CACHE.get(key)
    if cached is not None:
        (
            cached_auxiliary,
            cached_basis,
            cached_model,
            compensation,
            compact_to_comp,
            scale,
        ) = cached
        if (
            cached_auxiliary is not auxiliary_molecule
            or cached_basis is not compact_basis
            or cached_model is not model
        ):
            raise RuntimeError("compensation cache identity collision")
        compensation.set_geom_(
            [
                (
                    auxiliary_molecule.atom_symbol(atom),
                    auxiliary_molecule.atom_coord(atom),
                )
                for atom in range(auxiliary_molecule.natm)
            ],
            unit="Bohr",
        )
        return compensation, compact_to_comp, scale

    compensation = _compensation_molecule(auxiliary_molecule, model)
    compiled = compile_pyscf_auxiliary_multipoles(
        compensation,
        dtype=torch.float64,
        device="cpu",
        spacing=0.004,
        integration_spacing=0.001,
        relative_amplitude=1e-12,
        maximum_radius=max(12.0 * model.sigma, 8.0),
    )
    shell_map = _compensation_shell_map(compensation)
    comp_locations = compensation.ao_loc_nr()
    compact_to_comp = torch.empty(compact_basis.naux, dtype=torch.long)
    scale = torch.empty(compact_basis.naux, dtype=torch.float64)
    comp_moments = {
        (shell.atom, shell.angular): float(shell.moments[0])
        for shell in compiled.shells
    }
    for shell_index, shell in enumerate(compact_basis.shells):
        atom = int(auxiliary_molecule.bas_atom(shell_index))
        angular = int(auxiliary_molecule.bas_angular(shell_index))
        comp_shell = shell_map[(atom, angular)]
        component = torch.arange(shell.angular_channels)
        mapping = (
            int(comp_locations[comp_shell]) + component
        )[None].expand(shell.radial_channels, -1)
        selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
        compact_to_comp[selection] = mapping.reshape(-1)
        scale[selection] = shell.moments.repeat_interleave(
            shell.angular_channels
        ) / comp_moments[(atom, angular)]
    _COMPACT_TO_COMPENSATION_CACHE[key] = (
        auxiliary_molecule,
        compact_basis,
        model,
        compensation,
        compact_to_comp,
        scale,
    )
    return compensation, compact_to_comp, scale


def assemble_dense_gaussian_compensation_metric(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Assemble ``D.T M_comp D`` without any atom-centered grid.

    The compensation basis is tiny (one radial channel per atom/l).  Libcint
    is used here only as the exact small-system implementation of the smooth
    two-center control; the interface can later be backed by the same
    Fourier--Bessel pair evaluator without changing the compact operator.
    """

    compensation, mapping, scale = _compact_to_compensation_map(
        auxiliary_molecule, compact_basis, model
    )
    unit = torch.as_tensor(
        compensation.intor("int2c2e_sph"), dtype=dtype, device=device
    )
    mapping = mapping.to(device=device)
    scale = scale.to(dtype=dtype, device=device)
    return scale[:, None] * unit[mapping[:, None], mapping[None, :]] * scale[None]


def assemble_gaussian_compensation_far_metric(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return the exact smooth metric in the compressed atom/(l,m) basis.

    ``compile_auxiliary_moment_map`` maps every radial auxiliary function to
    one atom-local angular channel and supplies its physical multipole moment.
    The dense compact compensation metric therefore factorizes exactly as

    ``D.T @ far @ D``.

    Only ``far`` is materialized here.  Its dimension is the number of unique
    atom/(l,m) channels rather than the number of radial auxiliary functions.
    This is the exact Gaussian-control operator used by the qualified dense
    implementation; no mesh, cutoff, or fitted approximation is introduced.
    """

    compensation, far_to_comp, far_normalization = (
        _gaussian_compensation_far_map(
            auxiliary_molecule, compact_basis, model
        )
    )
    unit = torch.as_tensor(
        compensation.intor("int2c2e_sph"), dtype=dtype, device=device
    )
    far_to_comp = far_to_comp.to(device=device)
    normalization = far_normalization.to(dtype=dtype, device=device)
    return (
        normalization[:, None]
        * unit[far_to_comp[:, None], far_to_comp[None, :]]
        * normalization[None]
    )


def gaussian_compensation_far_self_diagonal(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return the exact far-channel self diagonal in linear work.

    Only same-shell two-center blocks are required.  This supplies the
    atom-block preconditioner used by the positive FFT metric without ever
    constructing the dense all-atom Gaussian far matrix.
    """

    compensation, far_to_comp, far_normalization = (
        _gaussian_compensation_far_map(
            auxiliary_molecule, compact_basis, model
        )
    )
    locations = compensation.ao_loc_nr()
    ao_diagonal = torch.empty(compensation.nao_nr(), dtype=torch.float64)
    for shell in range(compensation.nbas):
        start, stop = int(locations[shell]), int(locations[shell + 1])
        block = torch.as_tensor(
            compensation.intor_by_shell(
                "int2c2e_sph", (shell, shell)
            ),
            dtype=torch.float64,
        )
        ao_diagonal[start:stop] = torch.diagonal(block)
    far_to_comp = far_to_comp.to(device=device)
    normalization = far_normalization.to(dtype=dtype, device=device)
    return normalization.square() * ao_diagonal.to(
        dtype=dtype, device=device
    )[far_to_comp]


def _gaussian_compensation_far_map(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
):
    """Map physical atom/``(l,m)`` moments to unit compensation AOs."""

    compensation, compact_to_comp, compact_scale = _compact_to_compensation_map(
        auxiliary_molecule, compact_basis, model
    )
    from model.nao.multipole_metric import (
        compile_auxiliary_moment_map,
    )

    moment_map = compile_auxiliary_moment_map(compact_basis)
    auxiliary_to_far = moment_map.auxiliary_to_far.detach().cpu()
    auxiliary_moment = moment_map.auxiliary_moment.detach().cpu()
    far_rank = int(moment_map.far_rank)

    # Every compact radial function assigned to one far channel must point at
    # the same unit compensation AO.  Its compact-to-compensation scale is its
    # physical moment times a channel-only normalization.
    far_to_comp = torch.full((far_rank,), -1, dtype=torch.long)
    far_normalization = torch.empty(far_rank, dtype=torch.float64)
    for auxiliary in range(compact_basis.naux):
        far = int(auxiliary_to_far[auxiliary])
        comp = int(compact_to_comp[auxiliary])
        moment = float(auxiliary_moment[auxiliary])
        if abs(moment) < 1.0e-30:
            raise RuntimeError("zero auxiliary moment cannot define far metric")
        normalization = float(compact_scale[auxiliary]) / moment
        if int(far_to_comp[far]) < 0:
            far_to_comp[far] = comp
            far_normalization[far] = normalization
        elif int(far_to_comp[far]) != comp or not torch.isclose(
            far_normalization[far],
            torch.tensor(normalization, dtype=torch.float64),
            atol=1.0e-12,
            rtol=1.0e-12,
        ):
            raise RuntimeError(
                "compact radial channels disagree on compensation mapping"
            )
    if bool(torch.any(far_to_comp < 0)):
        raise RuntimeError("incomplete compressed compensation mapping")
    return compensation, far_to_comp, far_normalization


def compile_sparse_hybrid_compensation_metric(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    layout,
    centers: torch.Tensor,
    mesh_backend,
    boundary,
    *,
    mesh_maximum_angular: int = 1,
    mesh_replacement_cutoff: float = 10.0,
    direct_high_angular_cutoff: float = 16.0,
    bounded_pair_kernel: bool = False,
    atom_components=None,
    replace_complete_components: bool = False,
) -> SparseMetricCorrection:
    """Compile the bounded correction to a low-angular global mesh.

    Channels through ``mesh_maximum_angular`` are carried globally by one
    FFT.  Within ``mesh_replacement_cutoff`` their exact *discrete* B-spline
    pair block is subtracted and the continuous Gaussian block is restored.
    Any pair involving a higher angular channel is evaluated directly only
    inside ``direct_high_angular_cutoff``.  For bounded-density systems both
    sparse parts therefore contain O(N) blocks, while the remaining global
    work is O(N log N).
    """

    if mesh_maximum_angular < 0:
        raise ValueError("mesh angular cutoff must be nonnegative")
    if not 0.0 < mesh_replacement_cutoff <= direct_high_angular_cutoff:
        raise ValueError("invalid hybrid compensation cutoffs")
    if layout.rank == 0 or len(centers) == 0:
        raise ValueError("hybrid compensation metric requires channels")
    component_index = None
    if replace_complete_components:
        if atom_components is None:
            raise ValueError("complete-component replacement requires components")
        component_index = torch.full(
            (len(centers),), -1, dtype=torch.long, device=centers.device
        )
        for index, atoms in enumerate(atom_components):
            component_index[
                torch.as_tensor(atoms, dtype=torch.long, device=centers.device)
            ] = index
        if bool(torch.any(component_index < 0)):
            raise ValueError("atom components must partition all centers")
    compensation, far_to_comp, far_normalization = (
        _gaussian_compensation_far_map(
            auxiliary_molecule, compact_basis, model
        )
    )
    if layout.rank != len(far_to_comp):
        raise ValueError("far layout and compensation mapping disagree")
    shell_map = _compensation_shell_map(compensation)
    far_to_comp = far_to_comp.to(device=centers.device)
    normalization = far_normalization.to(
        dtype=centers.dtype, device=centers.device
    )
    keys = sorted(
        {
            (int(atom), int(angular))
            for atom, angular in zip(
                layout.atom.detach().cpu().tolist(),
                layout.angular.detach().cpu().tolist(),
                strict=True,
            )
        }
    )
    indices = {
        key: torch.nonzero(
            (layout.atom == key[0]) & (layout.angular == key[1])
        ).flatten()
        for key in keys
    }
    distance = torch.cdist(centers.detach(), centers.detach())
    records = []
    low_groups = {}
    for key_index, left_key in enumerate(keys):
        left_atom, left_angular = left_key
        left_index = indices[left_key]
        left_shell = shell_map[left_key]
        for right_key in keys[: key_index + 1]:
            right_atom, right_angular = right_key
            both_mesh = (
                left_angular <= mesh_maximum_angular
                and right_angular <= mesh_maximum_angular
            )
            pair_distance = float(distance[left_atom, right_atom])
            same_component = bool(
                component_index is not None
                and component_index[left_atom] == component_index[right_atom]
            )
            if (
                pair_distance > direct_high_angular_cutoff
                and not same_component
            ):
                continue
            right_index = indices[right_key]
            right_shell = shell_map[right_key]
            unit = torch.as_tensor(
                compensation.intor_by_shell(
                    "int2c2e_sph", (left_shell, right_shell)
                ),
                dtype=centers.dtype,
                device=centers.device,
            )
            direct = (
                normalization[left_index, None]
                * unit
                * normalization[right_index][None]
            )
            record = {
                "left_key": left_key,
                "right_key": right_key,
                "left_index": left_index,
                "right_index": right_index,
                "value": (
                    torch.zeros_like(direct)
                    if both_mesh
                    and pair_distance > mesh_replacement_cutoff
                    and not same_component
                    else direct
                ),
                "direct": direct,
                "both_mesh": both_mesh,
            }
            records.append(record)
            if both_mesh and (
                pair_distance <= mesh_replacement_cutoff or same_component
            ):
                low_groups.setdefault(
                    (left_angular, right_angular), []
                ).append(record)

    for (left_angular, right_angular), group in low_groups.items():
        mesh_blocks = mesh_backend.metric_pair_blocks(
            layout,
            centers,
            [record["left_key"][0] for record in group],
            [record["right_key"][0] for record in group],
            left_angular=left_angular,
            right_angular=right_angular,
            boundary=boundary,
            bounded_kernel=bounded_pair_kernel,
        )
        for record, mesh_block in zip(group, mesh_blocks, strict=True):
            record["value"] = record["value"] - mesh_block
    mesh_backend.clear_pair_kernel_caches()

    rows = []
    columns = []
    values = []
    reference_values = []
    for record in records:
        left = record["left_index"]
        right = record["right_index"]
        block = record["value"]
        rows.append(left[:, None].expand(-1, len(right)).reshape(-1))
        columns.append(right[None].expand(len(left), -1).reshape(-1))
        values.append(block.reshape(-1))
        reference_values.append(record["direct"].reshape(-1))
        if record["left_key"] != record["right_key"]:
            rows.append(right[:, None].expand(-1, len(left)).reshape(-1))
            columns.append(left[None].expand(len(right), -1).reshape(-1))
            values.append(block.mT.reshape(-1))
            reference_values.append(record["direct"].mT.reshape(-1))
    row = torch.cat(rows) if rows else torch.empty(
        0, dtype=torch.long, device=centers.device
    )
    column = torch.cat(columns) if columns else row.clone()
    value = torch.cat(values) if values else centers.new_zeros(0)
    reference_value = (
        torch.cat(reference_values) if reference_values else centers.new_zeros(0)
    )
    diagonal = centers.new_zeros(layout.rank)
    diagonal_selection = row == column
    diagonal.index_add_(
        0, row[diagonal_selection], value[diagonal_selection]
    )
    return SparseMetricCorrection(
        row=row,
        column=column,
        value=value,
        naux=layout.rank,
        diagonal=diagonal,
        block_count=len(records),
        auxiliary_atom=layout.atom,
        reference_value=reference_value,
    )


def contracted_gaussian_compensation_metric_force(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    coefficients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``-1/2 c.T M_comp c`` and its analytic atomic force."""

    energy, force = differentiable_gaussian_compensation_metric_force(
        auxiliary_molecule,
        compact_basis,
        model,
        coefficients.detach(),
    )
    return energy.detach(), force.detach()


def differentiable_gaussian_compensation_metric_force(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    coefficients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Gaussian compensation energy/force with a live ``c`` jet.

    Libcint supplies the value and analytic first nuclear derivative of the
    small Gaussian compensation metric.  Those arrays are geometry-local
    constants in this call, while all contractions with ``coefficients`` stay
    in Torch.  Consequently reverse mode through the returned force provides
    the exact mixed coefficient/geometry response required by learned
    auxiliary contractions without differentiating or approximating the
    integral generator.

    The returned force belongs to the metric contribution
    ``-1/2 c.T M_comp c`` used by the stationary RI energy.
    """

    compensation, mapping, scale = _compact_to_compensation_map(
        auxiliary_molecule, compact_basis, model
    )
    device = coefficients.device
    compact = coefficients.to(dtype=torch.float64)
    mapping = mapping.to(device=device)
    scale = scale.to(dtype=torch.float64, device=device)
    mapped = torch.zeros(
        compensation.nao_nr(), dtype=torch.float64, device=device
    )
    mapped = mapped.index_add(0, mapping, scale * compact)
    metric = torch.as_tensor(
        compensation.intor("int2c2e_sph"), dtype=torch.float64, device=device
    )
    energy = -0.5 * torch.dot(mapped, metric @ mapped)
    derivative = torch.as_tensor(
        compensation.intor("int2c2e_ip1_sph"),
        dtype=torch.float64,
        device=device,
    )
    force = torch.zeros(
        auxiliary_molecule.natm, 3, dtype=torch.float64, device=device
    )
    for atom, (_shell0, _shell1, start, stop) in enumerate(
        compensation.aoslice_by_atom()
    ):
        # ``int2c2e_ip1`` differentiates the bra electron coordinate.  A
        # center derivative contributes its negative, while symmetric bra
        # and ket terms cancel the 1/2 in ``-1/2 c.T M c``.
        force[atom] = -torch.einsum(
            "p,q,xpq->x", mapped[start:stop], mapped, derivative[:, start:stop]
        )
    return (
        energy.to(dtype=coefficients.dtype, device=coefficients.device),
        force.to(dtype=coefficients.dtype, device=coefficients.device),
    )


def contracted_hybrid_compensation_metric_force(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    layout,
    centers: torch.Tensor,
    mesh_backend,
    boundary,
    coefficients: torch.Tensor,
    *,
    mesh_maximum_angular: int = 1,
    mesh_replacement_cutoff: float = 10.0,
    direct_high_angular_cutoff: float = 16.0,
    bounded_pair_kernel: bool = False,
    atom_components=None,
    replace_complete_components: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contract the energy-consistent sparse-pair plus FFT metric VJP."""

    if not centers.requires_grad:
        raise ValueError("hybrid metric-force centers must require gradients")
    if coefficients.requires_grad:
        raise ValueError("stationary metric coefficients must be detached")
    from model.nao.multipole_metric import compile_auxiliary_moment_map

    moment_map = compile_auxiliary_moment_map(compact_basis)
    compressed = coefficients.new_zeros(moment_map.far_rank)
    compressed.index_add_(
        0,
        moment_map.auxiliary_to_far,
        moment_map.auxiliary_moment * coefficients,
    )
    low = layout.angular <= mesh_maximum_angular
    mesh_coefficients = compressed * low
    mesh_energy, mesh_force = mesh_backend.contracted_metric_force(
        mesh_coefficients, layout, centers, boundary
    )
    correction = compile_sparse_hybrid_compensation_metric(
        auxiliary_molecule,
        compact_basis,
        model,
        layout,
        centers,
        mesh_backend,
        boundary,
        mesh_maximum_angular=mesh_maximum_angular,
        mesh_replacement_cutoff=mesh_replacement_cutoff,
        direct_high_angular_cutoff=direct_high_angular_cutoff,
        bounded_pair_kernel=bounded_pair_kernel,
        atom_components=atom_components,
        replace_complete_components=replace_complete_components,
    )
    correction_energy = -0.5 * torch.dot(
        compressed, correction.apply(compressed)
    )
    (correction_gradient,) = torch.autograd.grad(
        correction_energy,
        centers,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )

    # PySCF supplies the continuous two-centre derivative for the exact pair
    # blocks.  Only bounded-neighbor shell pairs are visited; the global
    # low-angular interaction and its force remain on the FFT mesh.
    compensation, _far_to_comp, far_normalization = (
        _gaussian_compensation_far_map(
            auxiliary_molecule, compact_basis, model
        )
    )
    shell_map = _compensation_shell_map(compensation)
    normalization = far_normalization.to(dtype=torch.float64, device="cpu")
    far_cpu = compressed.detach().to(dtype=torch.float64, device="cpu")
    layout_atom = layout.atom.detach().cpu()
    layout_angular = layout.angular.detach().cpu()
    keys = sorted(
        {
            (int(atom), int(angular))
            for atom, angular in zip(
                layout_atom.tolist(), layout_angular.tolist(), strict=True
            )
        }
    )
    key_indices = {
        key: torch.nonzero(
            (layout_atom == key[0]) & (layout_angular == key[1])
        ).flatten()
        for key in keys
    }
    distance = torch.cdist(
        centers.detach().cpu(), centers.detach().cpu()
    )
    component_index = None
    if replace_complete_components:
        if atom_components is None:
            raise ValueError("complete-component replacement requires components")
        component_index = torch.full(
            (len(centers),), -1, dtype=torch.long
        )
        for index, atoms in enumerate(atom_components):
            component_index[torch.as_tensor(atoms, dtype=torch.long)] = index
        if bool(torch.any(component_index < 0)):
            raise ValueError("atom components must partition all centers")
    direct_force = torch.zeros(
        len(centers), 3, dtype=torch.float64, device="cpu"
    )
    for key_index, left_key in enumerate(keys):
        left_atom, left_angular = left_key
        left_index = key_indices[left_key]
        left_shell = shell_map[left_key]
        left_coefficients = normalization[left_index] * far_cpu[left_index]
        for right_key in keys[: key_index + 1]:
            right_atom, right_angular = right_key
            if left_atom == right_atom:
                continue
            both_mesh = (
                left_angular <= mesh_maximum_angular
                and right_angular <= mesh_maximum_angular
            )
            cutoff = (
                mesh_replacement_cutoff
                if both_mesh
                else direct_high_angular_cutoff
            )
            same_component = bool(
                component_index is not None
                and component_index[left_atom] == component_index[right_atom]
            )
            if (
                float(distance[left_atom, right_atom]) > cutoff
                and not same_component
            ):
                continue
            right_index = key_indices[right_key]
            right_coefficients = (
                normalization[right_index] * far_cpu[right_index]
            )
            derivative = torch.as_tensor(
                compensation.intor_by_shell(
                    "int2c2e_ip1_sph",
                    (left_shell, shell_map[right_key]),
                ),
                dtype=torch.float64,
            )
            pair_force = -torch.einsum(
                "p,q,xpq->x",
                left_coefficients,
                right_coefficients,
                derivative,
            )
            direct_force[left_atom] += pair_force
            direct_force[right_atom] -= pair_force
    return (
        mesh_energy + correction_energy.detach(),
        mesh_force
        - correction_gradient.detach()
        + direct_force.to(dtype=centers.dtype, device=centers.device),
    )

@dataclass(frozen=True)
class ChemicalDomainMetricPreconditioner:
    """Fixed nonoverlapping chemical-domain inverse blocks.

    A domain is an O(1)-sized bonded fragment chosen to capture strong local
    auxiliary charge-cancellation modes.  Domains must partition the atoms;
    overlapping Schwarz preconditioners require separate accumulation and
    weighting semantics.
    """

    atom_domains: tuple[tuple[int, ...], ...]
    indices: tuple[torch.Tensor, ...]
    inverse_blocks: tuple[torch.Tensor, ...]
    removed_modes: int

    def apply(self, vector: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(vector)
        for indices, inverse in zip(self.indices, self.inverse_blocks, strict=True):
            result[indices] = inverse @ vector[indices]
        return result

    def dense(self, size: int) -> torch.Tensor:
        matrix = self.inverse_blocks[0].new_zeros(size, size)
        for indices, inverse in zip(
            self.indices, self.inverse_blocks, strict=True
        ):
            matrix[indices[:, None], indices[None, :]] = inverse
        return matrix

    def apply_batch(self, vectors: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(vectors)
        for indices, inverse in zip(
            self.indices, self.inverse_blocks, strict=True
        ):
            result[:, indices] = vectors[:, indices] @ inverse.mT
        return result


def sparse_metric_atom_components(
    correction: SparseMetricCorrection,
) -> tuple[tuple[int, ...], ...]:
    """Return connected atom components of the compact local-metric graph."""

    if correction.auxiliary_atom is None:
        raise ValueError("metric correction lacks auxiliary atom metadata")
    auxiliary_atom = correction.auxiliary_atom.detach().cpu()
    atoms = sorted({int(atom) for atom in auxiliary_atom.tolist()})
    parent = {atom: atom for atom in atoms}

    def find(atom: int) -> int:
        while parent[atom] != atom:
            parent[atom] = parent[parent[atom]]
            atom = parent[atom]
        return atom

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    row_atom = auxiliary_atom[correction.row.detach().cpu()]
    column_atom = auxiliary_atom[correction.column.detach().cpu()]
    for left, right in zip(row_atom.tolist(), column_atom.tolist(), strict=True):
        union(int(left), int(right))
    components: dict[int, list[int]] = {}
    for atom in atoms:
        components.setdefault(find(atom), []).append(atom)
    return tuple(
        tuple(component) for _, component in sorted(components.items())
    )


def compile_sparse_far_component_metric_preconditioner(
    correction: SparseMetricCorrection,
    moment_map,
    far_interaction: torch.Tensor,
    atom_domains,
    *,
    diagonal_shift: float = 0.0,
) -> ChemicalDomainMetricPreconditioner:
    """Compile exact component inverse blocks without a global dense metric.

    Long-range coupling between components remains in the matrix-free metric;
    it is omitted only from this block-Jacobi preconditioner.
    """

    if correction.auxiliary_atom is None:
        raise ValueError("metric correction lacks auxiliary atom metadata")
    if diagonal_shift < 0.0:
        raise ValueError("diagonal shift must be nonnegative")
    if far_interaction.shape != (
        moment_map.far_rank,
        moment_map.far_rank,
    ):
        raise ValueError("far interaction has the wrong dimensions")
    domains = tuple(
        tuple(int(atom) for atom in domain) for domain in atom_domains
    )
    flattened = [atom for domain in domains for atom in domain]
    expected = sorted(
        {int(atom) for atom in correction.auxiliary_atom.tolist()}
    )
    if sorted(flattened) != expected or len(flattened) != len(set(flattened)):
        raise ValueError("component domains must partition all auxiliary atoms")

    indices_by_domain = []
    inverse_blocks = []
    auxiliary_atom = correction.auxiliary_atom
    for domain in domains:
        domain_tensor = torch.tensor(
            domain,
            dtype=auxiliary_atom.dtype,
            device=auxiliary_atom.device,
        )
        indices = torch.nonzero(
            torch.isin(auxiliary_atom, domain_tensor)
        ).flatten()
        lookup = torch.full(
            (correction.naux,),
            -1,
            dtype=torch.long,
            device=indices.device,
        )
        lookup[indices] = torch.arange(len(indices), device=indices.device)
        selected_entry = (lookup[correction.row] >= 0) & (
            lookup[correction.column] >= 0
        )
        block = correction.value.new_zeros(len(indices), len(indices))
        block.index_put_(
            (
                lookup[correction.row[selected_entry]],
                lookup[correction.column[selected_entry]],
            ),
            correction.value[selected_entry],
            accumulate=True,
        )
        mapping = moment_map.auxiliary_to_far[indices]
        moments = moment_map.auxiliary_moment[indices]
        block = block + (
            moments[:, None]
            * far_interaction[mapping[:, None], mapping[None, :]]
            * moments[None]
        )
        if diagonal_shift:
            block = block + diagonal_shift * torch.eye(
                len(indices), dtype=block.dtype, device=block.device
            )
        factor = torch.linalg.cholesky(0.5 * (block + block.mT))
        inverse_blocks.append(torch.cholesky_inverse(factor))
        indices_by_domain.append(indices)
    return ChemicalDomainMetricPreconditioner(
        atom_domains=domains,
        indices=tuple(indices_by_domain),
        inverse_blocks=tuple(inverse_blocks),
        removed_modes=0,
    )


def compile_sparse_pair_component_metric_preconditioner(
    correction: SparseMetricCorrection,
    moment_map,
    far_pairs: SparseMetricCorrection,
    atom_domains,
    *,
    diagonal_shift: float = 0.0,
    relative_eigenvalue_threshold: float = 0.0,
) -> ChemicalDomainMetricPreconditioner:
    """Compile domain inverses from sparse compact and far pair operators."""

    if correction.auxiliary_atom is None or far_pairs.auxiliary_atom is None:
        raise ValueError("sparse metric operators require atom metadata")
    if far_pairs.naux != moment_map.far_rank:
        raise ValueError("sparse far-pair rank disagrees with moment map")
    if diagonal_shift < 0.0:
        raise ValueError("diagonal shift must be nonnegative")
    domains = tuple(
        tuple(int(atom) for atom in domain) for domain in atom_domains
    )
    flattened = [atom for domain in domains for atom in domain]
    expected = sorted(
        {int(atom) for atom in correction.auxiliary_atom.tolist()}
    )
    if sorted(flattened) != expected or len(flattened) != len(set(flattened)):
        raise ValueError("component domains must partition all auxiliary atoms")

    indices_by_domain = []
    inverse_blocks = []
    removed_modes = 0
    auxiliary_atom = correction.auxiliary_atom
    far_atom = far_pairs.auxiliary_atom
    for domain in domains:
        domain_tensor = torch.tensor(
            domain, dtype=auxiliary_atom.dtype, device=auxiliary_atom.device
        )
        indices = torch.nonzero(torch.isin(auxiliary_atom, domain_tensor)).flatten()
        lookup = torch.full(
            (correction.naux,), -1, dtype=torch.long, device=indices.device
        )
        lookup[indices] = torch.arange(len(indices), device=indices.device)
        selected = (lookup[correction.row] >= 0) & (
            lookup[correction.column] >= 0
        )
        block = correction.value.new_zeros(len(indices), len(indices))
        block.index_put_(
            (
                lookup[correction.row[selected]],
                lookup[correction.column[selected]],
            ),
            correction.value[selected],
            accumulate=True,
        )

        far_indices = torch.nonzero(torch.isin(far_atom, domain_tensor)).flatten()
        far_lookup = torch.full(
            (far_pairs.naux,), -1, dtype=torch.long, device=indices.device
        )
        far_lookup[far_indices] = torch.arange(
            len(far_indices), device=indices.device
        )
        far_selected = (far_lookup[far_pairs.row] >= 0) & (
            far_lookup[far_pairs.column] >= 0
        )
        far_block = block.new_zeros(len(far_indices), len(far_indices))
        far_block.index_put_(
            (
                far_lookup[far_pairs.row[far_selected]],
                far_lookup[far_pairs.column[far_selected]],
            ),
            far_pairs.value[far_selected],
            accumulate=True,
        )
        far_to_local = torch.full(
            (far_pairs.naux,), -1, dtype=torch.long, device=indices.device
        )
        far_to_local[far_indices] = torch.arange(
            len(far_indices), device=indices.device
        )
        mapping = far_to_local[moment_map.auxiliary_to_far[indices]]
        moments = moment_map.auxiliary_moment[indices]
        block = block + (
            moments[:, None]
            * far_block[mapping[:, None], mapping[None, :]]
            * moments[None]
        )
        if diagonal_shift:
            block = block + diagonal_shift * torch.eye(
                len(indices), dtype=block.dtype, device=block.device
            )
        symmetric = 0.5 * (block + block.mT)
        if relative_eigenvalue_threshold == 0.0:
            factor = torch.linalg.cholesky(symmetric)
            inverse_blocks.append(torch.cholesky_inverse(factor))
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
            threshold = (
                relative_eigenvalue_threshold
                * eigenvalues.abs().max().clamp_min(1e-30)
            )
            retained = eigenvalues > threshold
            removed_modes += int(torch.count_nonzero(~retained))
            inverse_blocks.append(
                (eigenvectors[:, retained] / eigenvalues[retained])
                @ eigenvectors[:, retained].mT
            )
        indices_by_domain.append(indices)
    return ChemicalDomainMetricPreconditioner(
        atom_domains=domains,
        indices=tuple(indices_by_domain),
        inverse_blocks=tuple(inverse_blocks),
        removed_modes=removed_modes,
    )


def compile_chemical_domain_metric_preconditioner(
    metric: torch.Tensor,
    auxiliary_atom: torch.Tensor,
    atom_domains,
    *,
    relative_eigenvalue_threshold: float = 1e-8,
) -> ChemicalDomainMetricPreconditioner:
    """Compile exact inverse blocks over a fixed atom-domain partition."""

    if metric.ndim != 2 or metric.shape[0] != metric.shape[1]:
        raise ValueError("metric must be square")
    if auxiliary_atom.shape != (metric.shape[0],):
        raise ValueError("auxiliary atom metadata has the wrong size")
    domains = tuple(tuple(int(atom) for atom in domain) for domain in atom_domains)
    flattened = [atom for domain in domains for atom in domain]
    expected = sorted({int(atom) for atom in auxiliary_atom.tolist()})
    if sorted(flattened) != expected or len(flattened) != len(set(flattened)):
        raise ValueError("chemical domains must partition all auxiliary atoms")
    indices = []
    inverse_blocks = []
    removed = 0
    for domain in domains:
        domain_tensor = torch.tensor(
            domain,
            dtype=auxiliary_atom.dtype,
            device=auxiliary_atom.device,
        )
        selection = torch.nonzero(
            torch.isin(auxiliary_atom, domain_tensor)
        ).flatten()
        block = metric[selection[:, None], selection[None, :]]
        eigenvalues, eigenvectors = torch.linalg.eigh(block)
        threshold = (
            relative_eigenvalue_threshold
            * eigenvalues.abs().max().clamp_min(1e-30)
        )
        retained = eigenvalues > threshold
        removed += int(torch.count_nonzero(~retained))
        inverse = (eigenvectors[:, retained] / eigenvalues[retained]) @ (
            eigenvectors[:, retained].mT
        )
        indices.append(selection)
        inverse_blocks.append(inverse)
    return ChemicalDomainMetricPreconditioner(
        atom_domains=domains,
        indices=tuple(indices),
        inverse_blocks=tuple(inverse_blocks),
        removed_modes=removed,
    )


@dataclass(frozen=True)
class OverlappingChemicalDomainMetricPreconditioner:
    """Symmetric additive-Schwarz inverse over overlapping atom domains."""

    atom_domains: tuple[tuple[int, ...], ...]
    indices: tuple[torch.Tensor, ...]
    inverse_blocks: tuple[torch.Tensor, ...]
    removed_modes: int

    def apply(self, vector: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(vector)
        for indices, inverse in zip(self.indices, self.inverse_blocks, strict=True):
            result.index_add_(0, indices, inverse @ vector[indices])
        return result

    def dense(self, size: int) -> torch.Tensor:
        matrix = self.inverse_blocks[0].new_zeros(size, size)
        for indices, inverse in zip(
            self.indices, self.inverse_blocks, strict=True
        ):
            matrix.index_put_(
                (indices[:, None], indices[None, :]),
                inverse,
                accumulate=True,
            )
        return matrix

    def apply_batch(self, vectors: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(vectors)
        for indices, inverse in zip(
            self.indices, self.inverse_blocks, strict=True
        ):
            result.index_add_(1, indices, vectors[:, indices] @ inverse.mT)
        return result


@dataclass(frozen=True)
class SmoothedAggregationMetricPreconditioner:
    local: ChemicalDomainMetricPreconditioner | (
        OverlappingChemicalDomainMetricPreconditioner
    )
    coarse_vectors: torch.Tensor
    coarse_inverse: torch.Tensor
    local_spectral_radius: float
    effective_damping: float

    def apply(self, vector: torch.Tensor) -> torch.Tensor:
        return self.local.apply(vector) + self.coarse_vectors @ (
            self.coarse_inverse @ (self.coarse_vectors.mT @ vector)
        )

    def apply_batch(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.ndim != 2:
            raise ValueError("smoothed-aggregation batch must be two-dimensional")
        return self.local.apply_batch(vectors) + (
            (vectors @ self.coarse_vectors)
            @ self.coarse_inverse.mT
            @ self.coarse_vectors.mT
        )


def compile_smoothed_aggregation_metric_preconditioner(
    apply_metric_batch,
    local,
    constraint: torch.Tensor,
    size: int,
    *,
    modes: int,
    sweeps: int = 30,
    damping: float = 0.2,
    power_iterations: int = 8,
    seed: int = 20260730,
) -> SmoothedAggregationMetricPreconditioner:
    """Build a neutral near-null coarse space without a dense metric.

    Vectors are stored as batch rows during relaxation so the global metric
    backend can use a single batched FFT operation per smoothing sweep.
    """

    if modes <= 0 or modes > size:
        raise ValueError("coarse mode count must lie in [1, size]")
    if sweeps < 0:
        raise ValueError("smoothing sweep count cannot be negative")
    if not 0.0 < damping <= 1.0:
        raise ValueError("smoothing damping fraction must lie in (0, 1]")
    if power_iterations <= 0:
        raise ValueError("power iteration count must be positive")
    if constraint.ndim == 1:
        constraint = constraint[:, None]
    if constraint.ndim != 2 or constraint.shape[0] != size:
        raise ValueError("coarse constraints must have shape [size,count]")
    orthonormal, triangular = torch.linalg.qr(
        constraint, mode="reduced"
    )
    retained = torch.diagonal(triangular).abs() > 1.0e-12
    orthonormal = orthonormal[:, retained]
    generator = torch.Generator(device=constraint.device)
    generator.manual_seed(seed)
    vectors = torch.randn(
        modes,
        size,
        dtype=constraint.dtype,
        device=constraint.device,
        generator=generator,
    )

    def project(batch):
        return batch - (batch @ orthonormal) @ orthonormal.mT

    vectors = project(vectors)
    # ``local.apply(A v)`` is similar to the symmetric positive operator
    # B^(1/2) A B^(1/2), but its spectral scale is not generally unity.
    # A fixed Richardson step can therefore amplify the high end and make
    # the retained vectors *less* representative of the weak subspace.  A
    # deterministic block power estimate makes ``damping`` a dimensionless
    # fraction of 1/lambda_max instead.
    probe = vectors[: min(4, len(vectors))]
    probe = probe / torch.linalg.vector_norm(
        probe, dim=1, keepdim=True
    ).clamp_min(1.0e-30)
    local_spectral_radius = probe.new_tensor(1.0)
    for _ in range(power_iterations):
        applied = project(local.apply_batch(apply_metric_batch(probe)))
        norms = torch.linalg.vector_norm(applied, dim=1).clamp_min(1.0e-30)
        local_spectral_radius = norms.max()
        probe = applied / norms[:, None]
    effective_damping = damping / local_spectral_radius.clamp_min(1.0e-12)
    for _ in range(sweeps):
        vectors = vectors - effective_damping * local.apply_batch(
            apply_metric_batch(vectors)
        )
        vectors = project(vectors)
        vectors = torch.linalg.qr(vectors.mT, mode="reduced")[0].mT
    coarse_vectors = vectors.mT
    applied = apply_metric_batch(vectors)
    coarse_metric = vectors @ applied.mT
    coarse_inverse = torch.linalg.inv(
        0.5 * (coarse_metric + coarse_metric.mT)
    )
    return SmoothedAggregationMetricPreconditioner(
        local=local,
        coarse_vectors=coarse_vectors,
        coarse_inverse=coarse_inverse,
        local_spectral_radius=float(local_spectral_radius),
        effective_damping=float(effective_damping),
    )


def compile_overlapping_chemical_domain_metric_preconditioner(
    metric: torch.Tensor,
    auxiliary_atom: torch.Tensor,
    atom_domains,
    *,
    relative_eigenvalue_threshold: float = 1e-8,
) -> OverlappingChemicalDomainMetricPreconditioner:
    """Compile a fixed SPD additive-Schwarz chemical-domain preconditioner."""

    domains = tuple(tuple(int(atom) for atom in domain) for domain in atom_domains)
    covered = {atom for domain in domains for atom in domain}
    expected = {int(atom) for atom in auxiliary_atom.tolist()}
    if covered != expected:
        raise ValueError("overlapping chemical domains must cover all atoms")
    indices = []
    inverse_blocks = []
    removed = 0
    for domain in domains:
        domain_tensor = torch.tensor(
            domain,
            dtype=auxiliary_atom.dtype,
            device=auxiliary_atom.device,
        )
        selection = torch.nonzero(
            torch.isin(auxiliary_atom, domain_tensor)
        ).flatten()
        block = metric[selection[:, None], selection[None, :]]
        eigenvalues, eigenvectors = torch.linalg.eigh(block)
        threshold = (
            relative_eigenvalue_threshold
            * eigenvalues.abs().max().clamp_min(1e-30)
        )
        retained = eigenvalues > threshold
        removed += int(torch.count_nonzero(~retained))
        inverse = (eigenvectors[:, retained] / eigenvalues[retained]) @ (
            eigenvectors[:, retained].mT
        )
        indices.append(selection)
        inverse_blocks.append(inverse)
    return OverlappingChemicalDomainMetricPreconditioner(
        atom_domains=domains,
        indices=tuple(indices),
        inverse_blocks=tuple(inverse_blocks),
        removed_modes=removed,
    )


def compile_onsite_metric_preconditioner(
    correction: SparseMetricCorrection,
    moment_map,
    far_self_diagonal: torch.Tensor,
    *,
    relative_eigenvalue_threshold: float = 1e-8,
    diagonal_shift: float = 0.0,
) -> OnsiteMetricPreconditioner:
    """Build exact on-site blocks and remove small Coulomb eigenmodes."""

    if correction.auxiliary_atom is None:
        raise ValueError("metric correction lacks auxiliary atom metadata")
    auxiliary_atom = correction.auxiliary_atom
    blocks = []
    indices_by_atom = []
    removed = 0
    for atom in torch.unique(auxiliary_atom).tolist():
        indices = torch.nonzero(auxiliary_atom == atom).flatten()
        lookup = torch.full(
            (correction.naux,),
            -1,
            dtype=torch.long,
            device=indices.device,
        )
        lookup[indices] = torch.arange(len(indices), device=indices.device)
        selection = (auxiliary_atom[correction.row] == atom) & (
            auxiliary_atom[correction.column] == atom
        )
        block = correction.value.new_zeros(len(indices), len(indices))
        block.index_put_(
            (
                lookup[correction.row[selection]],
                lookup[correction.column[selection]],
            ),
            correction.value[selection],
            accumulate=True,
        )
        mapping = moment_map.auxiliary_to_far[indices]
        moments = moment_map.auxiliary_moment[indices]
        same_channel = mapping[:, None] == mapping[None, :]
        block = block + (
            moments[:, None] * moments[None, :] * far_self_diagonal[mapping][:, None] * same_channel
        )
        if diagonal_shift:
            block = block + diagonal_shift * torch.eye(
                len(indices), dtype=block.dtype, device=block.device
            )
        eigenvalues, eigenvectors = torch.linalg.eigh(block)
        threshold = relative_eigenvalue_threshold * eigenvalues.abs().max().clamp_min(1e-30)
        retained = eigenvalues > threshold
        removed += int(torch.count_nonzero(~retained))
        inverse = (eigenvectors[:, retained] / eigenvalues[retained]) @ (
            eigenvectors[:, retained].mT
        )
        indices_by_atom.append(indices)
        blocks.append(inverse)
    return OnsiteMetricPreconditioner(
        indices=tuple(indices_by_atom),
        inverse_blocks=tuple(blocks),
        removed_modes=removed,
    )


def _compensation_molecule(auxiliary_molecule, model):
    exponent = 1.0 / (2.0 * model.sigma**2)
    elements = {auxiliary_molecule.atom_symbol(atom) for atom in range(auxiliary_molecule.natm)}
    basis = {
        element: [[angular, [exponent, 1.0]] for angular in range(len(model.channels))]
        for element in elements
    }
    molecule = gto.M(
        atom=[
            (
                auxiliary_molecule.atom_symbol(atom),
                auxiliary_molecule.atom_coord(atom),
            )
            for atom in range(auxiliary_molecule.natm)
        ],
        basis=basis,
        unit="Bohr",
        cart=False,
        charge=auxiliary_molecule.charge,
        spin=auxiliary_molecule.spin,
        verbose=0,
    )
    return molecule


def _compensation_shell_map(molecule):
    return {
        (int(molecule.bas_atom(shell)), int(molecule.bas_angular(shell))): shell
        for shell in range(molecule.nbas)
    }


def compile_sparse_metric_correction(
    auxiliary_molecule,
    compact_basis: CompactMultipoleBasis,
    model: GaussianCompensationModel,
    *,
    value_threshold: float = 0.0,
    moment_spacing: float = 0.004,
    integral_strategy: str = "dense",
    moment_match_shadow: bool = True,
) -> SparseMetricCorrection:
    """Compile Gaussian-basis minus compensation shell-pair blocks.

    The original Gaussian block is a shadow reference for the smoothly
    compacted auxiliary shell. The difference becomes exact as the compact
    envelope is moved into the negligible Gaussian tail.
    """

    if auxiliary_molecule.cart:
        raise ValueError("spherical auxiliary basis is required")
    if len(compact_basis.shells) != auxiliary_molecule.nbas:
        raise ValueError("compact shells must match PySCF auxiliary shells")
    compensation = _compensation_molecule(auxiliary_molecule, model)
    compiled_compensation = compile_pyscf_auxiliary_multipoles(
        compensation,
        dtype=torch.float64,
        device="cpu",
        spacing=moment_spacing,
        integration_spacing=min(0.001, moment_spacing),
        relative_amplitude=1e-12,
        maximum_radius=max(12.0 * model.sigma, 8.0),
    )
    compensation_shells = _compensation_shell_map(compensation)
    compensation_moments = {
        (shell.atom, shell.angular): float(shell.moments[0])
        for shell in compiled_compensation.shells
    }
    ao_locations = auxiliary_molecule.ao_loc_nr()
    if integral_strategy == "dense":
        exact = torch.as_tensor(auxiliary_molecule.intor("int2c2e_sph"), dtype=torch.float64)
        compensation_dense = torch.as_tensor(compensation.intor("int2c2e_sph"), dtype=torch.float64)
        compensation_locations = compensation.ao_loc_nr()
        auxiliary_to_compensation = torch.empty(compact_basis.naux, dtype=torch.long)
        auxiliary_moment = torch.empty(compact_basis.naux, dtype=torch.float64)
        auxiliary_atom = torch.empty(compact_basis.naux, dtype=torch.long)
        auxiliary_cutoff = torch.empty(compact_basis.naux, dtype=torch.float64)
        compensation_moment_ao = torch.empty(compensation.nao_nr(), dtype=torch.float64)
        for shell in compiled_compensation.shells:
            selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
            compensation_moment_ao[selection] = shell.moments.repeat_interleave(
                shell.angular_channels
            )
        for shell_index, shell in enumerate(compact_basis.shells):
            atom = int(auxiliary_molecule.bas_atom(shell_index))
            angular = int(auxiliary_molecule.bas_angular(shell_index))
            comp_shell = compensation_shells[(atom, angular)]
            comp_start = int(compensation_locations[comp_shell])
            component = torch.arange(shell.angular_channels)
            mapping = (comp_start + component)[None].expand(shell.radial_channels, -1)
            selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
            auxiliary_to_compensation[selection] = mapping.reshape(-1)
            auxiliary_moment[selection] = shell.moments.repeat_interleave(shell.angular_channels)
            auxiliary_atom[selection] = atom
            auxiliary_cutoff[selection] = shell.cutoff
        if moment_match_shadow:
            shadow_basis = compile_pyscf_auxiliary_multipoles(
                auxiliary_molecule,
                dtype=torch.float64,
                device="cpu",
                spacing=moment_spacing,
                integration_spacing=min(0.001, moment_spacing),
                relative_amplitude=1e-12,
                maximum_radius=40.0,
            )
            shadow_moment = torch.empty_like(auxiliary_moment)
            for shell in shadow_basis.shells:
                selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
                shadow_moment[selection] = shell.moments.repeat_interleave(shell.angular_channels)
            shadow_scale = auxiliary_moment / shadow_moment
            exact *= shadow_scale[:, None] * shadow_scale[None, :]
        selected_compensation = compensation_dense[
            auxiliary_to_compensation[:, None],
            auxiliary_to_compensation[None, :],
        ]
        normalization = compensation_moment_ao[auxiliary_to_compensation]
        selected_compensation = selected_compensation / (
            normalization[:, None] * normalization[None, :]
        )
        exact -= auxiliary_moment[:, None] * auxiliary_moment[None, :] * selected_compensation
        centers = torch.as_tensor(auxiliary_molecule.atom_coords(), dtype=torch.float64)
        atom_distance = torch.cdist(centers, centers)
        local = atom_distance[auxiliary_atom[:, None], auxiliary_atom[None, :]] < (
            auxiliary_cutoff[:, None] + auxiliary_cutoff[None, :]
        )
        keep = local & (exact.abs() > value_threshold)
        row, column = torch.nonzero(keep, as_tuple=True)
        diagonal = torch.diagonal(exact).clone()
        total_frobenius = float(torch.linalg.vector_norm(exact[local]))
        discarded_frobenius = float(torch.linalg.vector_norm(exact[local & ~keep]))
        return SparseMetricCorrection(
            row=row,
            column=column,
            value=exact[row, column].clone(),
            naux=compact_basis.naux,
            diagonal=diagonal,
            block_count=int(torch.count_nonzero(local)),
            total_frobenius=total_frobenius,
            discarded_frobenius=discarded_frobenius,
            auxiliary_atom=auxiliary_atom,
        )
    if integral_strategy != "shell":
        raise ValueError("integral strategy must be dense or shell")
    rows = []
    columns = []
    values = []
    diagonal = torch.zeros(compact_basis.naux, dtype=torch.float64)
    block_count = 0
    centers = torch.as_tensor(auxiliary_molecule.atom_coords(), dtype=torch.float64)
    atom_shells = [[] for _ in range(auxiliary_molecule.natm)]
    auxiliary_atom = torch.empty(compact_basis.naux, dtype=torch.long)
    atom_cutoffs = torch.zeros(auxiliary_molecule.natm, dtype=torch.float64)
    for shell_index, compact_shell in enumerate(compact_basis.shells):
        atom = int(auxiliary_molecule.bas_atom(shell_index))
        atom_shells[atom].append(shell_index)
        auxiliary_atom[compact_shell.auxiliary_start : compact_shell.auxiliary_stop] = atom
        atom_cutoffs[atom] = max(float(atom_cutoffs[atom]), compact_shell.cutoff)
    distances = torch.cdist(centers, centers)
    shell_pairs = []
    for atom_i in range(auxiliary_molecule.natm):
        for atom_j in range(atom_i + 1):
            if float(distances[atom_i, atom_j]) >= float(
                atom_cutoffs[atom_i] + atom_cutoffs[atom_j]
            ):
                continue
            for raw_i in atom_shells[atom_i]:
                for raw_j in atom_shells[atom_j]:
                    shell_i, shell_j = max(raw_i, raw_j), min(raw_i, raw_j)
                    compact_i = compact_basis.shells[shell_i]
                    compact_j = compact_basis.shells[shell_j]
                    actual_atom_i = int(auxiliary_molecule.bas_atom(shell_i))
                    actual_atom_j = int(auxiliary_molecule.bas_atom(shell_j))
                    if float(distances[actual_atom_i, actual_atom_j]) < (
                        compact_i.cutoff + compact_j.cutoff
                    ):
                        shell_pairs.append((shell_i, shell_j))
    shell_pairs = sorted(set(shell_pairs))
    unit_cache = {}
    for shell_i, shell_j in shell_pairs:
        compact_i = compact_basis.shells[shell_i]
        compact_j = compact_basis.shells[shell_j]
        atom_i = int(auxiliary_molecule.bas_atom(shell_i))
        atom_j = int(auxiliary_molecule.bas_atom(shell_j))
        angular_i = int(auxiliary_molecule.bas_angular(shell_i))
        angular_j = int(auxiliary_molecule.bas_angular(shell_j))
        if max(angular_i, angular_j) >= len(model.channels):
            raise ValueError("compensation model lacks auxiliary angular channel")
        exact = torch.as_tensor(
            auxiliary_molecule.intor_by_shell("int2c2e_sph", (shell_i, shell_j)),
            dtype=torch.float64,
        )
        comp_i = compensation_shells[(atom_i, angular_i)]
        comp_j = compensation_shells[(atom_j, angular_j)]
        unit_key = (comp_i, comp_j)
        if unit_key not in unit_cache:
            unit_cache[unit_key] = torch.as_tensor(
                compensation.intor_by_shell("int2c2e_sph", (comp_i, comp_j)),
                dtype=torch.float64,
            ) / (
                compensation_moments[(atom_i, angular_i)]
                * compensation_moments[(atom_j, angular_j)]
            )
        unit = unit_cache[unit_key]
        moments_i = compact_i.moments
        moments_j = compact_j.moments
        angular_channels_i = 2 * angular_i + 1
        angular_channels_j = 2 * angular_j + 1
        compensation_block = torch.einsum("a,b,mn->ambn", moments_i, moments_j, unit).reshape(
            len(moments_i) * angular_channels_i,
            len(moments_j) * angular_channels_j,
        )
        correction = exact - compensation_block
        row_index = torch.arange(
            int(ao_locations[shell_i]),
            int(ao_locations[shell_i + 1]),
            dtype=torch.long,
        )
        column_index = torch.arange(
            int(ao_locations[shell_j]),
            int(ao_locations[shell_j + 1]),
            dtype=torch.long,
        )
        grid_row, grid_column = torch.meshgrid(row_index, column_index, indexing="ij")
        keep = correction.abs() > value_threshold
        rows.append(grid_row[keep])
        columns.append(grid_column[keep])
        values.append(correction[keep])
        if shell_i != shell_j:
            rows.append(grid_column[keep])
            columns.append(grid_row[keep])
            values.append(correction[keep])
        else:
            diagonal[row_index] += torch.diagonal(correction)
        block_count += 1
    return SparseMetricCorrection(
        row=torch.cat(rows),
        column=torch.cat(columns),
        value=torch.cat(values),
        naux=compact_basis.naux,
        diagonal=diagonal,
        block_count=block_count,
        auxiliary_atom=auxiliary_atom,
    )
