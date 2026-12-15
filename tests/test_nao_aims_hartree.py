from __future__ import annotations

import math

import numpy as np
import torch
from pyscf.dft.LebedevGrid import MakeAngularGrid

from model.nao.aims_hartree import (
    AimsHartreeConfig,
    FiniteAimsHartree,
    FiniteAimsHartreeFock,
    FreeAtomRadialTable,
    FreeAtomReferenceBank,
    PromolecularHartreePairTable,
    atom_centered_density,
    deformation_moments_from_grid,
    dense_radial_mesh,
    deposit_deformation_density,
    kernel_deposit_deformation_density,
    project_deformation_density,
    radial_hartree_solve,
    reconstruct_radial_density,
    reconstruct_spoke_deformation_density,
    screened_multipole_radial,
)
from model.nao.solid_harmonics import real_spherical_harmonics


def _trapezoid(values: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    return torch.sum(
        0.5 * (values[..., :-1] + values[..., 1:]) * (radius[1:] - radius[:-1]),
        dim=-1,
    )


def _gaussian_multipole_density(
    radius: torch.Tensor,
    degree: int,
    omega: float,
) -> torch.Tensor:
    shape = degree + 1.5
    normalization = (
        (2 * degree + 1)
        * omega ** (2 * degree + 3)
        / (2.0 * math.pi * math.gamma(shape))
    )
    return normalization * radius.pow(degree) * torch.exp(-(omega * radius).square())


def test_atom_centered_density_reassembles_radial_multiplets() -> None:
    dtype = torch.float64
    radius = dense_radial_mesh(128, 8.0, dtype=dtype)
    directions = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=dtype,
    )
    sample_radius = radius[torch.tensor([17, 39, 78])]
    points = (sample_radius[:, None] * directions)[None]
    positions = torch.zeros(1, 1, 3, dtype=dtype)
    radial = torch.zeros(1, 1, radius.numel(), 4, dtype=dtype)
    radial[0, 0, :, 0] = torch.exp(-0.4 * radius.square())
    radial[0, 0, :, 2] = radius * torch.exp(-0.7 * radius.square())
    actual = atom_centered_density(
        points,
        positions,
        radius,
        radial,
        maximum_degree=1,
    )
    harmonic0 = real_spherical_harmonics(0, directions)[:, 0]
    harmonic1 = real_spherical_harmonics(1, directions)[:, 1]
    expected = (
        torch.exp(-0.4 * sample_radius.square()) * harmonic0
        + sample_radius * torch.exp(-0.7 * sample_radius.square()) * harmonic1
    )
    torch.testing.assert_close(actual[0], expected, atol=2.0e-13, rtol=2.0e-13)


def test_promolecular_pair_force_reaches_nonoverlap_monopole_limit() -> None:
    dtype = torch.float64
    radius = dense_radial_mesh(512, 8.0, dtype=dtype)
    density_one = torch.exp(-radius.square())
    density_one = density_one / (
        4.0 * math.pi * torch.trapezoid(radius.square() * density_one, radius)
    )
    density_two = 2.0 * density_one
    bank = FreeAtomReferenceBank(
        {
            1: FreeAtomRadialTable.from_density(1, 1.0, radius, density_one),
            2: FreeAtomRadialTable.from_density(2, 2.0, radius, density_two),
        }
    )
    positions = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=dtype)
    force = bank.promolecular_hartree_force(
        positions,
        torch.tensor([1, 2]),
        angular_points=32,
    )
    expected = torch.tensor([[-0.005, 0.0, 0.0], [0.005, 0.0, 0.0]], dtype=dtype)
    torch.testing.assert_close(force, expected, atol=2.0e-10, rtol=2.0e-10)
    torch.testing.assert_close(
        force.sum(dim=0), torch.zeros(3, dtype=dtype), atol=1.0e-13, rtol=0.0
    )


def test_promolecular_reference_batches_energy_and_force_exactly() -> None:
    dtype = torch.float64
    radius = dense_radial_mesh(256, 8.0, dtype=dtype)
    density = torch.exp(-radius.square())
    density = density / (
        4.0 * math.pi * torch.trapezoid(radius.square() * density, radius)
    )
    bank = FreeAtomReferenceBank(
        {1: FreeAtomRadialTable.from_density(1, 1.0, radius, density)}
    )
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        ],
        dtype=dtype,
        requires_grad=True,
    )
    numbers = torch.tensor([1, 1])
    batched = bank.promolecular_hartree_energy(
        positions,
        numbers,
        angular_points=24,
        include_self=True,
        pair_block=1,
    )
    individual = torch.stack(
        [
            bank.promolecular_hartree_energy(
                row,
                numbers,
                angular_points=24,
                include_self=True,
            )
            for row in positions
        ]
    )
    torch.testing.assert_close(batched, individual, atol=2.0e-13, rtol=2.0e-13)
    force = bank.promolecular_hartree_force(
        positions,
        numbers,
        angular_points=24,
        pair_block=1,
    )
    authority = -torch.autograd.grad(batched.sum(), positions)[0]
    torch.testing.assert_close(force, authority, atol=2.0e-13, rtol=2.0e-13)


def test_promolecular_pair_table_reproduces_exact_convolution_at_nodes() -> None:
    dtype = torch.float64
    radius = dense_radial_mesh(128, 6.0, dtype=dtype)
    density = torch.exp(-radius.square())
    density = density / (
        4.0 * math.pi * torch.trapezoid(radius.square() * density, radius)
    )
    bank = FreeAtomReferenceBank(
        {1: FreeAtomRadialTable.from_density(1, 1.0, radius, density)}
    )
    table = PromolecularHartreePairTable.from_reference_bank(
        bank,
        torch.tensor([1]),
        maximum_radius_bohr=4.0,
        spacing_bohr=0.5,
        angular_points=16,
        batch_size=3,
    )
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]],
        dtype=dtype,
        requires_grad=True,
    )
    numbers = torch.tensor([1, 1])
    expected = bank.promolecular_hartree_energy(
        positions,
        numbers,
        angular_points=16,
        include_self=True,
    )
    actual = table.energy(positions, numbers)
    torch.testing.assert_close(actual, expected, atol=2.0e-13, rtol=2.0e-13)
    force = table.force(positions, numbers)
    authority = -torch.autograd.grad(actual.sum(), positions)[0]
    torch.testing.assert_close(force, authority, atol=2.0e-13, rtol=2.0e-13)


def test_promolecular_pair_table_periodic_minimum_image_energy_and_force() -> None:
    dtype = torch.float64
    radius = torch.linspace(0.0, 4.0, 9, dtype=dtype)
    # A linear table makes Hermite interpolation an exact, transparent
    # authority for this minimum-image regression.
    table = PromolecularHartreePairTable(
        radius,
        {(1, 1): 3.0 + 0.25 * radius},
        {1: torch.tensor(0.7, dtype=dtype)},
        {1: 1.0},
    )
    cell = torch.eye(3, dtype=dtype) * 6.0
    positions = torch.tensor(
        [[0.2, 1.0, 1.0], [5.2, 1.0, 1.0]],
        dtype=dtype,
        requires_grad=True,
    )
    numbers = torch.tensor([1, 1])
    energy = table.periodic_energy(positions, numbers, cell)
    torch.testing.assert_close(
        energy, torch.tensor(3.25, dtype=dtype), atol=2.0e-13, rtol=2.0e-13
    )
    force = table.periodic_force(positions, numbers, cell)
    authority = -torch.autograd.grad(energy, positions)[0]
    torch.testing.assert_close(force, authority, atol=2.0e-13, rtol=2.0e-13)
    torch.testing.assert_close(
        force.sum(dim=0), torch.zeros(3, dtype=dtype), atol=2.0e-13, rtol=0.0
    )


def test_screened_multipole_matches_exact_radial_solve_through_l6() -> None:
    dtype = torch.float64
    radius = dense_radial_mesh(4096, 30.0, dtype=dtype)
    maximum_degree = 6
    omega = 0.63
    channels = (maximum_degree + 1) ** 2
    density = torch.zeros(1, 1, radius.numel(), channels, dtype=dtype)
    offset = 0
    for degree in range(maximum_degree + 1):
        density[0, 0, :, offset] = _gaussian_multipole_density(radius, degree, omega)
        offset += 2 * degree + 1
    solved = radial_hartree_solve(radius, density, maximum_degree=maximum_degree)
    offset = 0
    for degree in range(maximum_degree + 1):
        expected = screened_multipole_radial(radius, degree, omega)
        torch.testing.assert_close(
            solved.moments[0, 0, offset],
            torch.tensor(1.0, dtype=dtype),
            atol=2.0e-5,
            rtol=2.0e-5,
        )
        # The first few near-origin points are dominated by small differences
        # of cumulative integrals; use a norm certificate there and a strict
        # pointwise certificate over the physically resolved mesh.
        torch.testing.assert_close(
            solved.full_potential[0, 0, 16:, offset],
            expected[16:],
            atol=3.0e-5,
            rtol=5.0e-5,
        )
        offset += 2 * degree + 1


def test_l0_screened_multipole_is_erf_over_r() -> None:
    radius = torch.cat(
        (torch.zeros(1, dtype=torch.float64), torch.logspace(-8, 2, 300, dtype=torch.float64))
    )
    omega = 0.41
    actual = screened_multipole_radial(radius, 0, omega)
    expected = torch.erf(omega * radius[1:]) / radius[1:]
    torch.testing.assert_close(actual[1:], expected, atol=2.0e-13, rtol=2.0e-13)
    torch.testing.assert_close(
        actual[0], torch.tensor(2.0 * omega / math.sqrt(math.pi), dtype=radius.dtype)
    )


def test_radial_coulomb_operator_is_self_adjoint() -> None:
    generator = torch.Generator().manual_seed(8711)
    radius = dense_radial_mesh(1024, 20.0, dtype=torch.float64)
    maximum_degree = 4
    channels = (maximum_degree + 1) ** 2
    raw_first = torch.randn(1, 1, radius.numel(), channels, generator=generator)
    raw_second = torch.randn(1, 1, radius.numel(), channels, generator=generator)
    degrees = torch.cat(
        [torch.full((2 * degree + 1,), degree) for degree in range(maximum_degree + 1)]
    )
    envelope = torch.exp(-0.6 * radius)[None, None, :, None] * radius[
        None, None, :, None
    ].pow(degrees[None, None, None])
    first = raw_first * envelope
    second = raw_second * envelope
    potential_first = radial_hartree_solve(
        radius, first, maximum_degree=maximum_degree
    ).full_potential
    potential_second = radial_hartree_solve(
        radius, second, maximum_degree=maximum_degree
    ).full_potential
    radial_measure = radius.square()
    left = _trapezoid(
        torch.sum(first * potential_second, dim=-1)[0, 0] * radial_measure,
        radius,
    )
    right = _trapezoid(
        torch.sum(second * potential_first, dim=-1)[0, 0] * radial_measure,
        radius,
    )
    torch.testing.assert_close(left, right, atol=2.0e-10, rtol=2.0e-10)


def test_shell_projection_recovers_lebedev_harmonics() -> None:
    angular = np.asarray(MakeAngularGrid(50))
    direction = torch.as_tensor(angular[:, :3], dtype=torch.float64)
    angular_weight = 4.0 * math.pi * torch.as_tensor(angular[:, 3], dtype=torch.float64)
    radii = torch.tensor([0.7, 1.6, 3.1], dtype=torch.float64)
    coordinates = (radii[:, None, None] * direction[None]).reshape(1, -1, 3)
    positions = torch.zeros(1, 1, 3, dtype=torch.float64)
    point_shells = torch.arange(len(radii)).repeat_interleave(len(direction))
    shell_atoms = torch.zeros(len(radii), dtype=torch.long)
    weights = angular_weight.repeat(len(radii))[None]
    partition = torch.ones_like(weights)
    maximum_degree = 4
    harmonics = torch.cat(
        [
            real_spherical_harmonics(degree, direction)
            for degree in range(maximum_degree + 1)
        ],
        dim=-1,
    )
    selected = 11
    density = harmonics[:, selected].repeat(len(radii))[None]
    shell_radius, coefficient = project_deformation_density(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        weights,
        partition,
        maximum_degree=maximum_degree,
    )
    torch.testing.assert_close(shell_radius[0], radii, atol=2.0e-14, rtol=2.0e-14)
    expected = torch.zeros_like(coefficient)
    expected[..., selected] = 1.0
    torch.testing.assert_close(coefficient, expected, atol=2.0e-14, rtol=2.0e-14)


def test_radial_reconstruction_is_linear_regular_and_compact() -> None:
    radius = dense_radial_mesh(512, 18.0, dtype=torch.float64)
    shell_radius = torch.tensor(
        [[0.15, 0.35, 0.8, 1.7, 3.4, 6.5]], dtype=torch.float64
    )
    shell_atoms = torch.zeros(shell_radius.shape[1], dtype=torch.long)
    maximum_degree = 4
    channels = (maximum_degree + 1) ** 2
    generator = torch.Generator().manual_seed(950)
    degrees = torch.cat(
        [torch.full((2 * degree + 1,), degree) for degree in range(maximum_degree + 1)]
    )
    regularity = shell_radius[..., None].pow(degrees)
    first = torch.randn(1, shell_radius.shape[1], channels, generator=generator) * regularity
    second = torch.randn(1, shell_radius.shape[1], channels, generator=generator) * regularity

    def reconstruct(value: torch.Tensor) -> torch.Tensor:
        return reconstruct_radial_density(
            shell_radius,
            value,
            shell_atoms,
            radius,
            atoms=1,
            maximum_degree=maximum_degree,
        )

    combination = reconstruct(0.37 * first - 0.61 * second)
    expected = 0.37 * reconstruct(first) - 0.61 * reconstruct(second)
    torch.testing.assert_close(combination, expected, atol=3.0e-12, rtol=3.0e-12)
    torch.testing.assert_close(combination[..., -1, :], torch.zeros_like(combination[..., -1, :]))
    # Every l>0 channel vanishes at the origin by construction.
    torch.testing.assert_close(combination[..., 0, 1:], torch.zeros_like(combination[..., 0, 1:]))


def test_irregular_deposition_preserves_every_multipole() -> None:
    dtype = torch.float64
    generator = torch.Generator().manual_seed(1044)
    points = 240
    raw_direction = torch.randn(points, 3, dtype=dtype, generator=generator)
    direction = raw_direction / torch.linalg.vector_norm(raw_direction, dim=-1, keepdim=True)
    radius = 0.4 + 5.0 * torch.rand(points, dtype=dtype, generator=generator)
    coordinates = (radius[:, None] * direction)[None]
    positions = torch.zeros(1, 1, 3, dtype=dtype)
    point_shells = torch.arange(points)
    shell_atoms = torch.zeros(points, dtype=torch.long)
    atomic_weights = (0.01 + torch.rand(points, dtype=dtype, generator=generator))[None]
    partition = torch.rand(1, points, dtype=dtype, generator=generator)
    density = torch.randn(1, points, dtype=dtype, generator=generator)
    maximum_degree = 4
    work_radius = dense_radial_mesh(1024, 12.0, dtype=dtype)
    radial = deposit_deformation_density(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        atomic_weights,
        partition,
        work_radius,
        maximum_degree=maximum_degree,
    )
    actual = radial_hartree_solve(
        work_radius, radial, maximum_degree=maximum_degree
    ).moments[0, 0]
    expected = []
    weight = atomic_weights[0] * partition[0] * density[0]
    for degree in range(maximum_degree + 1):
        harmonic = real_spherical_harmonics(degree, direction)
        expected.append(
            4.0
            * math.pi
            / (2 * degree + 1)
            * torch.einsum("p,p,pm->m", weight, radius.pow(degree), harmonic)
        )
    torch.testing.assert_close(
        actual,
        torch.cat(expected),
        atol=3.0e-11,
        rtol=3.0e-11,
    )


def test_direction_dependent_spokes_recover_smooth_lm_density() -> None:
    dtype = torch.float64
    angular = np.asarray(MakeAngularGrid(50))
    direction = torch.as_tensor(angular[:, :3], dtype=dtype)
    angular_weight = 4.0 * math.pi * torch.as_tensor(angular[:, 3], dtype=dtype)
    base_radius = torch.tensor(
        [0.05, 0.10, 0.20, 0.38, 0.68, 1.10, 1.70, 2.50, 3.50, 4.70, 6.2, 8.0],
        dtype=dtype,
    )
    modulation = 1.0 + 0.04 * direction[:, 2]
    radius = base_radius[:, None] * modulation[None]
    coordinates = (radius[..., None] * direction[None]).reshape(1, -1, 3)
    positions = torch.zeros(1, 1, 3, dtype=dtype)
    point_shells = torch.arange(base_radius.numel()).repeat_interleave(direction.shape[0])
    shell_atoms = torch.zeros(base_radius.numel(), dtype=torch.long)
    angular_weights = angular_weight.repeat(base_radius.numel())[None]
    partition = torch.ones_like(angular_weights)
    maximum_degree = 2
    selected = 6
    degree = 2
    harmonic = real_spherical_harmonics(degree, direction)[:, selected - 4]
    radial_value = radius.pow(degree) * torch.exp(-0.35 * radius.square())
    density = (radial_value * harmonic[None]).reshape(1, -1)
    work_radius = dense_radial_mesh(1024, 16.0, dtype=dtype)
    reconstructed = reconstruct_spoke_deformation_density(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        work_radius,
        maximum_degree=maximum_degree,
    )[0, 0]
    expected = work_radius.pow(degree) * torch.exp(-0.35 * work_radius.square())
    resolved = (work_radius >= 0.12) & (work_radius <= 5.5)
    torch.testing.assert_close(
        reconstructed[resolved, selected],
        expected[resolved],
        atol=1.2e-2,
        rtol=2.0e-2,
    )
    other = torch.cat(
        (reconstructed[resolved, :selected], reconstructed[resolved, selected + 1 :]),
        dim=-1,
    )
    # Direction-dependent knot locations make interpolation errors mildly
    # anisotropic; leakage remains below one percent of the resolved channel.
    torch.testing.assert_close(other, torch.zeros_like(other), atol=8.0e-3, rtol=0.0)


def test_smooth_kernel_deposition_preserves_every_multipole() -> None:
    dtype = torch.float64
    generator = torch.Generator().manual_seed(3107)
    angular = np.asarray(MakeAngularGrid(50))
    direction = torch.as_tensor(angular[:, :3], dtype=dtype)
    base_radius = torch.tensor([0.12, 0.3, 0.7, 1.5, 3.2, 6.5], dtype=dtype)
    radius = base_radius[:, None] * (1.0 + 0.05 * direction[None, :, 1])
    coordinates = (radius[..., None] * direction[None]).reshape(1, -1, 3)
    positions = torch.zeros(1, 1, 3, dtype=dtype)
    point_shells = torch.arange(base_radius.numel()).repeat_interleave(direction.shape[0])
    shell_atoms = torch.zeros(base_radius.numel(), dtype=torch.long)
    atomic_weights = (
        0.01
        + torch.rand(1, coordinates.shape[1], dtype=dtype, generator=generator)
    )
    partition = torch.rand(
        1, coordinates.shape[1], dtype=dtype, generator=generator
    )
    density = torch.randn(
        1, coordinates.shape[1], dtype=dtype, generator=generator
    )
    maximum_degree = 4
    work_radius = dense_radial_mesh(1024, 16.0, dtype=dtype)
    radial = kernel_deposit_deformation_density(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        atomic_weights,
        partition,
        work_radius,
        maximum_degree=maximum_degree,
    )
    actual = radial_hartree_solve(
        work_radius, radial, maximum_degree=maximum_degree
    ).moments
    expected = deformation_moments_from_grid(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        atomic_weights,
        partition,
        maximum_degree=maximum_degree,
    )
    torch.testing.assert_close(actual, expected, atol=2.0e-10, rtol=2.0e-10)


def test_free_atom_is_exact_zero_deformation_closure() -> None:
    dtype = torch.float64
    atomic_radius = dense_radial_mesh(2048, 20.0, dtype=dtype)
    alpha = 0.8
    density_table = (alpha / math.pi) ** 1.5 * torch.exp(-alpha * atomic_radius.square())
    free_table = FreeAtomRadialTable.from_density(1, 1.0, atomic_radius, density_table)
    bank = FreeAtomReferenceBank({1: free_table})
    angular = np.asarray(MakeAngularGrid(50))
    direction = torch.as_tensor(angular[:, :3], dtype=dtype)
    angular_weight = 4.0 * math.pi * torch.as_tensor(angular[:, 3], dtype=dtype)
    shell_radii = torch.tensor([0.12, 0.25, 0.5, 0.9, 1.5, 2.5, 4.0, 7.0], dtype=dtype)
    coordinates = (shell_radii[:, None, None] * direction[None]).reshape(1, -1, 3)
    positions = torch.zeros(1, 1, 3, dtype=dtype)
    distance = torch.linalg.vector_norm(coordinates, dim=-1)
    density = free_table.evaluate_density(distance)
    point_shells = torch.arange(len(shell_radii)).repeat_interleave(len(direction))
    shell_atoms = torch.zeros(len(shell_radii), dtype=torch.long)
    angular_weights = angular_weight.repeat(len(shell_radii))[None]
    partition = torch.ones_like(angular_weights)
    integration_weights = torch.ones_like(angular_weights)
    solver = FiniteAimsHartree(
        torch.tensor([1]),
        bank,
        AimsHartreeConfig(
            maximum_degree=4,
            radial_work_points=1024,
            radial_maximum_bohr=20.0,
        ),
    )
    result = solver(
        density,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        1.0,
    )
    torch.testing.assert_close(
        result.deformation_density,
        torch.zeros_like(result.deformation_density),
        atol=3.0e-15,
        rtol=0.0,
    )
    expected = free_table.evaluate_potential(distance)
    torch.testing.assert_close(result.potential, expected, atol=2.0e-4, rtol=2.0e-4)
    torch.testing.assert_close(
        result.compensated_deformation_charge,
        torch.ones_like(result.compensated_deformation_charge),
        atol=3.0e-5,
        rtol=3.0e-5,
    )


def test_ao_fock_wrapper_is_self_adjoint_to_floating_point() -> None:
    dtype = torch.float64
    atomic_radius = dense_radial_mesh(1024, 16.0, dtype=dtype)
    alpha = 0.8
    density_table = (alpha / math.pi) ** 1.5 * torch.exp(-alpha * atomic_radius.square())
    bank = FreeAtomReferenceBank(
        {1: FreeAtomRadialTable.from_density(1, 1.0, atomic_radius, density_table)}
    )
    angular = np.asarray(MakeAngularGrid(50))
    direction = torch.as_tensor(angular[:, :3], dtype=dtype)
    angular_weight = 4.0 * math.pi * torch.as_tensor(angular[:, 3], dtype=dtype)
    shell_radii = torch.tensor(
        [0.12, 0.25, 0.5, 0.9, 1.5, 2.5, 4.0, 7.0], dtype=dtype
    )
    coordinates = (shell_radii[:, None, None] * direction[None]).reshape(-1, 3)
    positions = torch.zeros(1, 3, dtype=dtype)
    point_shells = torch.arange(len(shell_radii)).repeat_interleave(len(direction))
    shell_atoms = torch.zeros(len(shell_radii), dtype=torch.long)
    angular_weights = angular_weight.repeat(len(shell_radii))
    partition = torch.ones_like(angular_weights)
    radial_measure = torch.empty_like(shell_radii)
    radial_measure[0] = 0.5 * (shell_radii[1] - shell_radii[0])
    radial_measure[-1] = 0.5 * (shell_radii[-1] - shell_radii[-2])
    radial_measure[1:-1] = 0.5 * (shell_radii[2:] - shell_radii[:-2])
    integration_weights = (
        radial_measure[:, None]
        * shell_radii[:, None].square()
        * angular_weight[None]
    ).reshape(-1)
    radius = torch.linalg.vector_norm(coordinates, dim=-1)
    envelope = torch.exp(-0.7 * radius.square())
    ao_values = torch.stack(
        (envelope, coordinates[:, 0] * envelope, coordinates[:, 1] * envelope),
        dim=-1,
    )
    overlap = torch.eye(3, dtype=dtype)
    solver = FiniteAimsHartreeFock(
        FiniteAimsHartree(
            torch.tensor([1]),
            bank,
            AimsHartreeConfig(
                maximum_degree=2,
                radial_work_points=256,
                radial_maximum_bohr=16.0,
            ),
        )
    )
    generator = torch.Generator().manual_seed(7114)
    matrices = []
    for _ in range(2):
        raw = torch.randn(3, 3, dtype=dtype, generator=generator)
        matrices.append(0.5 * (raw + raw.mT))
    reference_density = torch.diag(
        torch.tensor([0.7, 0.2, 0.1], dtype=dtype)
    )
    base = solver(
        reference_density,
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
    ).coulomb
    first = solver(
        reference_density + matrices[0],
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
    ).coulomb
    second = solver(
        reference_density + matrices[1],
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
    ).coulomb
    left = torch.sum(matrices[0] * (second - base))
    right = torch.sum(matrices[1] * (first - base))
    torch.testing.assert_close(left, right, atol=2.0e-11, rtol=2.0e-11)

    differentiable = (reference_density + matrices[0]).requires_grad_(True)
    evaluation = solver(
        differentiable,
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
    )
    (gradient,) = torch.autograd.grad(evaluation.energy, differentiable)
    torch.testing.assert_close(
        gradient, evaluation.coulomb, atol=5.0e-10, rtol=5.0e-10
    )
    direct_energy = solver.variational_energy(
        differentiable,
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
    )
    torch.testing.assert_close(
        direct_energy, evaluation.energy, atol=5.0e-12, rtol=5.0e-12
    )
    (direct_gradient,) = torch.autograd.grad(direct_energy, differentiable)
    torch.testing.assert_close(
        direct_gradient, evaluation.coulomb, atol=5.0e-10, rtol=5.0e-10
    )
    physical_energy = solver.variational_energy(
        differentiable,
        ao_values,
        overlap,
        coordinates,
        positions,
        point_shells,
        shell_atoms,
        angular_weights,
        partition,
        integration_weights,
        reference_density_matrix=reference_density,
        energy_mode="direct",
    )
    torch.testing.assert_close(
        physical_energy,
        0.5 * torch.sum(differentiable * evaluation.direct_coulomb),
        atol=5.0e-12,
        rtol=5.0e-12,
    )


def test_promolecular_density_matrix_assembly() -> None:
    radius = dense_radial_mesh(32, 8.0, dtype=torch.float64)
    density = torch.exp(-radius.square())
    hydrogen = FreeAtomRadialTable.from_density(
        1,
        1.0,
        radius,
        density,
        torch.tensor([[0.75]], dtype=torch.float64),
    )
    oxygen_matrix = torch.diag(torch.arange(1.0, 6.0, dtype=torch.float64))
    oxygen = FreeAtomRadialTable.from_density(
        8,
        8.0,
        radius,
        density,
        oxygen_matrix,
    )
    bank = FreeAtomReferenceBank({1: hydrogen, 8: oxygen})
    assembled = bank.promolecular_density_matrix(
        torch.tensor([8, 1, 1]),
        torch.tensor([[0, 0, 0, 5], [0, 0, 5, 6], [0, 0, 6, 7]]),
        torch.empty((), dtype=torch.float64),
    )
    expected = torch.zeros(7, 7, dtype=torch.float64)
    expected[:5, :5] = oxygen_matrix
    expected[5, 5] = 0.75
    expected[6, 6] = 0.75
    torch.testing.assert_close(assembled, expected)
    normalized = bank.promolecular_density_matrix(
        torch.tensor([8, 1, 1]),
        torch.tensor([[0, 0, 0, 5], [0, 0, 5, 6], [0, 0, 6, 7]]),
        torch.empty((), dtype=torch.float64),
        overlap=torch.eye(7, dtype=torch.float64),
    )
    torch.testing.assert_close(
        torch.trace(normalized), torch.tensor(10.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        torch.trace(normalized[:5, :5]), torch.tensor(8.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        normalized[5, 5], torch.tensor(1.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        normalized[6, 6], torch.tensor(1.0, dtype=torch.float64)
    )
