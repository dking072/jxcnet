"""Contracts for measure-consistent atom-grid transport."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from model.pbe_operator.transport_quadrature import (
    assemble_transport_grid,
    assemble_transport_patch,
    becke_value_and_vjp,
    merge_transport_grids,
    normalize_transport_block_multipliers,
    point_energy_partials,
    real_spherical_harmonics,
    spherical_exponential_map,
    spherical_harmonic_projection,
    spherical_tangent_modes,
    spherical_transport_area_jacobian,
    transport_stability_loss,
)
from model.grids.becke import (
    becke_partition_weights,
    becke_partition_weights_components,
)


torch.set_default_dtype(torch.float64)


def test_component_becke_recovers_global_operator_as_link_cutoff_grows():
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [9.0, 0.0, 0.0], [10.4, -0.1, 0.0]],
        requires_grad=True,
    )
    parent = torch.tensor([0, 1, 2, 3, 0, 2])
    offsets = torch.tensor(
        [[0.2, 0.1, 0.0], [-0.2, 0.0, 0.1], [0.1, 0.2, 0.0],
         [-0.1, -0.2, 0.0], [0.4, -0.1, 0.1], [-0.3, 0.1, -0.1]]
    )
    coordinates = positions[parent] + offsets
    adjustment = torch.zeros(4, 4)
    expected = becke_partition_weights(
        coordinates, positions, parent, adjustment
    )
    actual = becke_partition_weights_components(
        coordinates,
        positions,
        parent,
        adjustment,
        link_cutoff_bohr=20.0,
    )
    torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-14)
    expected_gradient = torch.autograd.grad(expected.sum(), positions, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual.sum(), positions)[0]
    torch.testing.assert_close(
        actual_gradient, expected_gradient, atol=2e-13, rtol=2e-13
    )


def _template() -> SimpleNamespace:
    offsets = torch.tensor(
        [
            [0.25, 0.0, 0.0],
            [-0.25, 0.0, 0.0],
            [0.0, 0.60, 0.0],
            [0.0, -0.60, 0.0],
            [0.20, 0.0, 0.0],
            [-0.20, 0.0, 0.0],
            [0.0, 0.55, 0.0],
            [0.0, -0.55, 0.0],
        ]
    )
    return SimpleNamespace(
        offsets=offsets,
        raw_weights=torch.tensor(
            [0.1, 0.1, 0.4, 0.4, 0.15, 0.15, 0.35, 0.35]
        ),
        parent_atoms=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        point_blocks=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        a_matrix=torch.zeros(2, 2),
    )


def test_transport_identity_is_exact_in_all_provenance_modes():
    template = _template()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    coordinates = positions[template.parent_atoms] + template.offsets
    results = [
        assemble_transport_grid(
            template, positions, coordinates, measure_mode=mode
        )
        for mode in ("sampling", "pushforward", "complete")
    ]
    for result in results[1:]:
        assert torch.allclose(
            result.grid_weights, results[0].grid_weights, atol=1e-14
        )
        assert torch.allclose(
            result.pushed_atomic_weights,
            results[0].pushed_atomic_weights,
            atol=1e-14,
        )
    assert torch.equal(
        results[0].transport_jacobian,
        torch.ones_like(results[0].transport_jacobian),
    )


def test_complete_transport_applies_ratio_once_and_recomputes_becke():
    template = _template()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    reference = positions[template.parent_atoms] + template.offsets
    moved = positions[template.parent_atoms] + 1.03 * template.offsets
    radial = torch.tensor([1.09, 0.97, 1.04, 0.94])
    sampling = assemble_transport_grid(
        template,
        positions,
        moved,
        radial_jacobian=radial,
        measure_mode="sampling",
    )
    pushforward = assemble_transport_grid(
        template,
        positions,
        moved,
        radial_jacobian=radial,
        measure_mode="pushforward",
    )
    complete = assemble_transport_grid(
        template,
        positions,
        moved,
        radial_jacobian=radial,
        measure_mode="complete",
    )
    point_radial = radial[template.point_blocks]
    assert torch.allclose(
        pushforward.grid_weights,
        template.raw_weights * point_radial * pushforward.partition,
    )
    assert torch.allclose(
        pushforward.pushed_atomic_weights,
        template.raw_weights * point_radial,
    )
    assert torch.allclose(
        complete.grid_weights,
        template.raw_weights * point_radial * complete.partition,
    )
    assert torch.allclose(
        complete.grid_weights,
        complete.pushed_atomic_weights * complete.partition,
    )
    assert torch.allclose(
        sampling.pushed_atomic_weights, template.raw_weights
    )
    assert not torch.allclose(sampling.grid_weights, complete.grid_weights)
    assert not torch.allclose(
        pushforward.partition, complete.partition
    )
    assert torch.allclose(complete.reference_coordinates, reference)


def test_native_atomic_weights_bypass_parent_measure_reconstruction():
    template = _template()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    coordinates = (
        positions[template.parent_atoms] + 1.01 * template.offsets
    )
    native = 1.37 * template.raw_weights
    transport = assemble_transport_grid(
        template,
        positions,
        coordinates,
        radial_jacobian=torch.full_like(template.raw_weights, 1.37),
        atomic_weights=native,
        measure_mode="complete",
    )
    torch.testing.assert_close(
        transport.pushed_atomic_weights,
        native,
        rtol=0.0,
        atol=0.0,
    )


def test_native_atomic_weights_admit_signed_lebedev_rules():
    template = _template()
    template.raw_weights = template.raw_weights * torch.tensor(
        [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
    )
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    coordinates = (
        positions[template.parent_atoms] + 1.01 * template.offsets
    )
    native = 1.37 * template.raw_weights
    transport = assemble_transport_grid(
        template,
        positions,
        coordinates,
        radial_jacobian=torch.full_like(template.raw_weights, 1.37),
        atomic_weights=native,
        measure_mode="complete",
    )
    torch.testing.assert_close(
        transport.pushed_atomic_weights,
        native,
        rtol=0.0,
        atol=0.0,
    )
    assert bool((transport.radial_jacobian > 0.0).all())


def test_atomic_pooling_uses_q_push_and_explicitly_rejects_becke():
    """M5: Becke belongs to final integration, never TP-down pooling."""

    template = _template()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    moved = positions[template.parent_atoms] + 1.04 * template.offsets
    radial = torch.tensor([1.08, 0.95, 1.03, 0.97])
    transport = assemble_transport_grid(
        template,
        positions,
        moved,
        radial_jacobian=radial,
        measure_mode="complete",
    )
    point_tensor = torch.linspace(-0.7, 1.1, len(moved))
    correct = torch.zeros(2)
    wrong = torch.zeros(2)
    correct.index_add_(
        0,
        template.parent_atoms,
        transport.pushed_atomic_weights * point_tensor,
    )
    wrong.index_add_(
        0,
        template.parent_atoms,
        transport.grid_weights * point_tensor,
    )
    assert not torch.allclose(correct, wrong)
    assert torch.allclose(
        transport.grid_weights,
        transport.pushed_atomic_weights * transport.partition,
    )


def test_shared_block_multiplier_preserves_each_atomic_measure():
    template = _template()
    point_weights = template.raw_weights * torch.tensor(
        [0.8, 1.1, 1.2, 0.9, 1.3, 0.7, 0.95, 1.05]
    )
    raw = torch.tensor([0.7, 1.4, 1.8, 0.6])
    normalized = normalize_transport_block_multipliers(
        point_weights,
        raw,
        template.point_blocks,
        torch.tensor([0, 0, 1, 1]),
        2,
    )
    original = torch.zeros(2)
    changed = torch.zeros(2)
    original.index_add_(0, template.parent_atoms, point_weights)
    changed.index_add_(
        0,
        template.parent_atoms,
        point_weights * normalized[template.point_blocks],
    )
    assert torch.allclose(changed, original, atol=1e-14)


def test_structured_patch_has_own_measure_and_merges_atom_contiguously():
    template = _template()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]])
    base_coordinates = (
        positions[template.parent_atoms] + template.offsets
    )
    base = assemble_transport_grid(
        template, positions, base_coordinates, measure_mode="complete"
    )
    parent = torch.tensor([1, 0])
    reference_offsets = torch.tensor(
        [[0.0, 0.0, 0.3], [0.1, 0.2, 0.0]]
    )
    patch = assemble_transport_patch(
        reference_offsets,
        torch.tensor([0.03, 0.04]),
        parent,
        positions,
        1.01 * reference_offsets,
        torch.tensor([1.02, 0.98]),
        template.a_matrix,
    )
    assert torch.allclose(
        patch.grid_weights,
        patch.reference_weights
        * patch.transport_jacobian
        * patch.partition,
    )
    merged = merge_transport_grids(
        base, template.parent_atoms, [patch], atoms=2
    )
    assert torch.equal(merged.atomic_grid_sizes, torch.tensor([5, 5]))
    assert torch.equal(
        merged.parent_atoms,
        torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
    )
    assert torch.count_nonzero(merged.source_kind == 1) == 2


def test_becke_independent_node_and_nuclear_vjp_matches_autograd():
    template = _template()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.1, 0.2, -0.1]], requires_grad=True
    )
    coordinates = (
        positions[template.parent_atoms] + 1.02 * template.offsets
    ).detach().requires_grad_(True)
    probe = torch.linspace(-0.7, 0.9, len(coordinates))
    result = becke_value_and_vjp(
        coordinates,
        positions,
        template.parent_atoms,
        template.a_matrix,
        probe,
    )
    reference_coordinate, reference_nuclear = torch.autograd.grad(
        torch.sum(result.values * probe), (coordinates, positions)
    )
    assert torch.allclose(
        result.coordinate_gradient, reference_coordinate, atol=1e-13
    )
    assert torch.allclose(
        result.nuclear_gradient, reference_nuclear, atol=1e-13
    )


def test_point_energy_partials_close_scalar_energy():
    density = torch.tensor([-0.4, 0.3, -0.2])
    weights = torch.tensor([0.2, 0.5, 0.7])
    energy, contribution, derivative = point_energy_partials(
        density, weights
    )
    assert torch.allclose(energy, torch.dot(density, weights))
    assert torch.allclose(contribution, density * weights)
    assert torch.equal(derivative, weights)


def test_transport_stability_is_zero_at_identity():
    coordinates = torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.7, -0.2]])
    jacobian = torch.ones(2)
    loss = transport_stability_loss(
        coordinates,
        coordinates,
        jacobian,
    )
    assert float(loss) == 0.0


def test_spherical_tangent_modes_are_tangent():
    directions = torch.tensor(
        [[0.2, 0.4, 0.7], [-0.5, 0.3, 0.1]]
    )
    directions = directions / torch.linalg.vector_norm(
        directions, dim=-1, keepdim=True
    )
    gradient, curl = spherical_tangent_modes(directions, 3)
    assert gradient.shape == (2, 15, 3)
    assert curl.shape == gradient.shape
    assert torch.max(
        torch.abs(torch.einsum("pmx,px->pm", gradient, directions))
    ) < 2e-13
    assert torch.max(
        torch.abs(torch.einsum("pmx,px->pm", curl, directions))
    ) < 2e-13


def test_spherical_harmonic_projection_recovers_declared_mode():
    generator = torch.Generator().manual_seed(7)
    directions = torch.randn(80, 3, generator=generator)
    directions = directions / torch.linalg.vector_norm(
        directions, dim=-1, keepdim=True
    )
    harmonics = torch.cat(
        (
            torch.ones(80, 1),
            real_spherical_harmonics(directions, 3),
        ),
        dim=-1,
    )
    values = 0.4 * harmonics[:, 2] - 1.7 * harmonics[:, 10]
    coefficients, power = spherical_harmonic_projection(
        values, directions, torch.ones(80), maximum_degree=3
    )
    assert torch.allclose(coefficients[2], torch.tensor(0.4), atol=2e-11)
    assert torch.allclose(coefficients[10], torch.tensor(-1.7), atol=2e-11)
    assert power[3] > power[1]


def test_spherical_exponential_and_area_jacobian_are_identity_at_zero():
    directions = torch.tensor(
        [[0.2, 0.4, 0.7], [-0.5, 0.3, 0.1]]
    )
    directions = directions / torch.linalg.vector_norm(
        directions, dim=-1, keepdim=True
    )
    mapped = spherical_exponential_map(
        directions, torch.zeros_like(directions)
    )
    assert torch.allclose(mapped, directions, atol=2e-14)
    coefficients = torch.zeros(2, 8)
    mapped, area = spherical_transport_area_jacobian(
        directions,
        coefficients,
        coefficients,
        maximum_degree=2,
        maximum_displacement=0.1,
    )
    assert torch.allclose(mapped, directions, atol=2e-14)
    assert torch.allclose(area, torch.ones_like(area), atol=2e-12)
