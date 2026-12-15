"""Contracts for solver-free finite-cell analytic exchange."""

from __future__ import annotations

import math

import torch

from model.hybrid.analytic_grid_exchange import (
    FiniteCellAnalyticExchange,
    compile_analytic_grid_exchange_topology,
    finite_cell_coulomb,
)


def _inputs(dtype: torch.dtype = torch.float64):
    generator = torch.Generator().manual_seed(1701)
    atoms = torch.tensor([1, 8])
    sizes = torch.tensor([3, 2])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [2.1, -0.1, 0.2]]], dtype=dtype
    )
    local = torch.tensor(
        [
            [0.1, 0.0, 0.0],
            [-0.2, 0.15, 0.0],
            [0.0, -0.1, 0.2],
            [0.15, 0.0, -0.1],
            [-0.15, 0.1, 0.05],
        ],
        dtype=dtype,
    )
    owners = torch.tensor([0, 0, 0, 1, 1])
    coordinates = positions[:, owners] + local[None]
    ao = torch.randn(1, 5, 4, dtype=dtype, generator=generator)
    raw = torch.randn(1, 4, 4, dtype=dtype, generator=generator)
    density = 0.5 * (raw + raw.mT)
    weights = torch.tensor([[0.21, 0.17, 0.13, 0.24, 0.19]], dtype=dtype)
    atomic_weights = torch.tensor(
        [[0.31, 0.29, 0.27, 0.35, 0.33]], dtype=dtype
    )
    return (
        atoms,
        sizes,
        positions,
        coordinates,
        ao,
        density,
        weights,
        atomic_weights,
    )


def test_finite_cell_coulomb_has_exact_coincident_limit_and_gradient() -> None:
    displacement = torch.zeros(1, 2, 2, 3, dtype=torch.float64, requires_grad=True)
    left = torch.tensor([[0.4, 0.7]], dtype=torch.float64)
    right = torch.tensor([[0.5, 0.8]], dtype=torch.float64)
    value = finite_cell_coulomb(displacement, left, right)
    kappa = (
        2.0 * (left.square()[:, :, None] + right.square()[:, None, :])
    ).rsqrt()
    torch.testing.assert_close(value, 2.0 * kappa / math.sqrt(math.pi))
    (gradient,) = torch.autograd.grad(value.sum(), displacement)
    assert torch.equal(gradient, torch.zeros_like(gradient))


def test_blocked_energy_operator_and_autograd_are_one_scalar() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    model = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]), initial_width_scale=0.9
    ).double()
    density = density.requires_grad_(True)
    topology = compile_analytic_grid_exchange_topology(sizes, positions)
    result = model.evaluate(
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
        topology=topology,
    )
    (autograd_operator,) = torch.autograd.grad(result.energy.sum(), density)
    torch.testing.assert_close(result.operator, autograd_operator, rtol=1.0e-11, atol=1.0e-11)
    torch.testing.assert_close(result.operator, result.operator.mT)
    assert result.atom_pairs == 3
    assert result.point_pair_scalars == 19
    assert result.largest_point_pair_block == 9


def test_blocked_result_matches_dense_point_pair_authority() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    model = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]), initial_width_scale=1.2
    ).double()
    topology = compile_analytic_grid_exchange_topology(sizes, positions)
    result = model.evaluate(
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
        topology=topology,
    )

    widths = model._cell_widths(  # noqa: SLF001 - independent dense authority
        raw_weights,
        topology,
        model._atom_species(atoms),  # noqa: SLF001
        batch=1,
        dtype=density.dtype,
        device=density.device,
    )
    displacement = coordinates[:, :, None, :] - coordinates[:, None, :, :]
    full = finite_cell_coulomb(displacement, widths, widths)
    lr = finite_cell_coulomb(
        displacement, widths, widths, omega_bohr_inverse=model.omega_bohr_inverse
    )
    owners = torch.tensor([0, 0, 0, 1, 1])
    atom_distance = torch.linalg.vector_norm(
        positions[:, owners, None, :] - positions[:, None, owners, :], dim=-1
    )
    coordinate = (
        (atom_distance - model.lr_switch_start_bohr)
        / (model.lr_switch_stop_bohr - model.lr_switch_start_bohr)
    ).clamp(0.0, 1.0)
    switch = coordinate**3 * (10.0 + coordinate * (-15.0 + 6.0 * coordinate))
    kernel = model.short_range_fraction * (full - lr) + (1.0 - switch) * lr
    h = weights[:, :, None] * weights[:, None, :] * kernel
    gamma = ao @ density @ ao.mT
    dense_energy = -0.5 * torch.sum(h * gamma.square(), dim=(-1, -2))
    dense_operator = -ao.mT @ (h * gamma) @ ao
    torch.testing.assert_close(result.energy, dense_energy, rtol=1.0e-11, atol=1.0e-11)
    torch.testing.assert_close(result.operator, dense_operator, rtol=1.0e-11, atol=1.0e-11)


def test_hvp_is_linear_self_adjoint_and_matches_operator_difference() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    model = FiniteCellAnalyticExchange(torch.tensor([1, 8])).double()
    topology = compile_analytic_grid_exchange_topology(sizes, positions)
    generator = torch.Generator().manual_seed(99)
    left = torch.randn(density.shape, dtype=density.dtype, generator=generator)
    right = torch.randn(density.shape, dtype=density.dtype, generator=generator)
    left = 0.5 * (left + left.mT)
    right = 0.5 * (right + right.mT)

    def hvp(value: torch.Tensor) -> torch.Tensor:
        return model.hvp(
            value,
            ao,
            coordinates,
            weights,
            raw_weights,
            sizes,
            positions,
            atoms,
            topology=topology,
        )

    torch.testing.assert_close(hvp(left + right), hvp(left) + hvp(right))
    torch.testing.assert_close(
        torch.sum(left * hvp(right)),
        torch.sum(hvp(left) * right),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    reference = model.evaluate(
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
        topology=topology,
    ).operator
    displaced = model.evaluate(
        density + 0.3 * left,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
        topology=topology,
    ).operator
    torch.testing.assert_close(displaced - reference, 0.3 * hvp(left))


def test_topology_skin_does_not_change_physical_cutoff() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    cutoff = 2.0
    model = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]),
        pair_cutoff_bohr=cutoff,
        pair_cutoff_onset_fraction=0.8,
    ).double()
    sparse = compile_analytic_grid_exchange_topology(
        sizes, positions, pair_cutoff_bohr=cutoff
    )
    skinned = compile_analytic_grid_exchange_topology(
        sizes, positions, pair_cutoff_bohr=cutoff, skin_bohr=0.5
    )
    assert len(sparse.atom_pairs) == 2
    assert len(skinned.atom_pairs) == 3
    arguments = (
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
    )
    torch.testing.assert_close(
        model(*arguments, topology=sparse),
        model(*arguments, topology=skinned),
    )


def test_element_radial_widths_are_shared_and_trainable() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    model = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]),
        initial_width_scale=0.5,
        radial_shells_by_atomic_number={1: 3, 8: 2},
        angular_points_per_shell=1,
        trainable_radial_widths=True,
    ).double()
    topology = compile_analytic_grid_exchange_topology(sizes, positions)
    energy = model(
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
        topology=topology,
    )
    energy.sum().backward()
    assert model.radial_log_width_offsets.grad is not None
    assert torch.count_nonzero(model.radial_log_width_offsets.grad) == 5

    repeated_sizes = torch.tensor([3, 3, 2])
    repeated_positions = torch.cat(
        (positions[:, :1], positions[:, :1] + 1.0, positions[:, 1:2]), dim=1
    )
    repeated_topology = compile_analytic_grid_exchange_topology(
        repeated_sizes, repeated_positions
    )
    repeated_species = model._atom_species(torch.tensor([1, 1, 8]))  # noqa: SLF001
    repeated_raw = torch.ones(1, 8, dtype=torch.float64)
    widths = model._cell_widths(  # noqa: SLF001
        repeated_raw,
        repeated_topology,
        repeated_species,
        batch=1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(widths[:, :3], widths[:, 3:6])


def test_two_gaussian_cell_is_normalized_quadratic_and_trainable() -> None:
    atoms, sizes, positions, coordinates, ao, density, weights, raw_weights = _inputs()
    single = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]), initial_width_scale=0.4
    ).double()
    duplicated = FiniteCellAnalyticExchange(
        torch.tensor([1, 8]),
        initial_width_scale=0.4,
        gaussian_components=2,
        component_width_multipliers=(1.0, 1.0),
        component_weights=(0.2, 0.8),
        trainable_components=True,
    ).double()
    topology = compile_analytic_grid_exchange_topology(sizes, positions)
    arguments = (
        density,
        ao,
        coordinates,
        weights,
        raw_weights,
        sizes,
        positions,
        atoms,
    )
    torch.testing.assert_close(
        duplicated(*arguments, topology=topology),
        single(*arguments, topology=topology),
    )
    energy = duplicated(*arguments, topology=topology)
    doubled = duplicated(
        2.0 * density, *arguments[1:], topology=topology
    )
    torch.testing.assert_close(doubled, 4.0 * energy)
    energy.sum().backward()
    assert duplicated.component_log_width_multipliers.grad is not None
    assert duplicated.component_logits.grad is not None
    assert torch.isfinite(duplicated.component_log_width_multipliers.grad).all()
    assert torch.isfinite(duplicated.component_logits.grad).all()
