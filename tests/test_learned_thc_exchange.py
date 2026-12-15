"""Algebra and variational contracts for local dual-cell THC exchange."""

from __future__ import annotations

import torch
from e3nn import o3

from model.hybrid.learned_thc_exchange import (
    AtomLocalDualTHCContext,
    ElementSlotCellWidths,
    ElementSlotReferenceWeights,
    ElementSharedLowRankDualizer,
    EquivariantEquiformerSO3RadialAngularDualizer,
    EquiformerSO3RadialAngularDualizer,
    EnvironmentElementSlotGridWeights,
    EnvironmentPairLocalAxialCoreCorrection,
    EnvironmentSO3RadialAngularDualizer,
    LocalAOAtomLocalDualTHCContext,
    MessagePassingSO3RadialAngularDualizer,
    NeighborFieldSO3RadialAngularDualizer,
    PairLocalRadialCoreScale,
    PairLocalSO3CoreCorrection,
    PairLocalAxialCoreCorrection,
    PerAtomLowRankDualizer,
    SO3InvariantRadialAngularDualizer,
    apply_combined_low_rank_dualization,
    apply_low_rank_dualization,
    monopole_preserving_right_modes,
)


class _InvariantBackbone(torch.nn.Module):
    feature_widths = (5,)

    def hub_features_batch(self, positions, atomic_numbers):
        del atomic_numbers
        displacement = positions[:, :, None, :] - positions[:, None, :, :]
        atoms = positions.shape[1]
        diagonal = torch.eye(
            atoms, dtype=torch.bool, device=positions.device
        )[None]
        squared = displacement.square().sum(dim=-1)
        distance = torch.where(
            diagonal,
            torch.zeros_like(squared),
            (squared + diagonal.to(squared)).sqrt(),
        )
        features = torch.stack(
            (
                torch.ones_like(distance).sum(dim=-1),
                distance.sum(dim=-1),
                distance.square().sum(dim=-1),
                torch.exp(-distance).sum(dim=-1),
                torch.cos(distance).sum(dim=-1),
            ),
            dim=-1,
        )
        return [features[..., None]]


class _EquivariantBackbone(torch.nn.Module):
    feature_widths = (3, 3, 3)

    def hub_features_batch(self, positions, atomic_numbers):
        del atomic_numbers
        displacement = positions[:, :, None, :] - positions[:, None, :, :]
        atoms = positions.shape[1]
        diagonal = torch.eye(atoms, dtype=torch.bool, device=positions.device)[None]
        safe_displacement = torch.where(
            diagonal[..., None],
            torch.tensor([1.0, 0.0, 0.0], dtype=positions.dtype, device=positions.device),
            displacement,
        )
        distance = torch.linalg.vector_norm(safe_displacement, dim=-1)
        envelope = torch.where(diagonal, torch.zeros_like(distance), torch.exp(-distance))
        result = []
        for degree in range(3):
            harmonic = o3.spherical_harmonics(
                degree,
                safe_displacement,
                normalize=True,
                normalization="integral",
            ).to(distance)
            radial = torch.stack(
                (envelope, envelope * distance, envelope * distance.square()),
                dim=-1,
            )
            result.append(torch.einsum("bajc,bajm->bacm", radial, harmonic))
        return result


def test_element_slot_reference_weights_are_element_shared() -> None:
    initial = torch.tensor(
        [[1.0, -0.5, 0.25], [3.0, 2.0, 1.0]], dtype=torch.float64
    )
    model = ElementSlotReferenceWeights(torch.tensor([1, 8]), initial).double()
    numbers = torch.tensor([8, 1, 8, 1])
    actual = model(numbers)
    torch.testing.assert_close(actual[0], initial[1])
    torch.testing.assert_close(actual[1], initial[0])
    torch.testing.assert_close(actual[2], actual[0])
    torch.testing.assert_close(actual[3], actual[1])
    # Model size is fixed by species and atom-local slots, not molecule size.
    assert sum(parameter.numel() for parameter in model.parameters()) == 6


def test_environment_slot_grid_is_identity_initialized_and_rotation_safe() -> None:
    generator = torch.Generator().manual_seed(733)
    initial = torch.randn(2, 7, generator=generator, dtype=torch.float64)
    model = EnvironmentElementSlotGridWeights(
        torch.tensor([1, 6]),
        initial,
        separation_radial_channels=3,
        point_radial_channels=2,
        maximum_angular=2,
        cutoff_bohr=4.0,
        slot_specific=True,
    ).double()
    numbers = torch.tensor([6, 1, 1])
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.3, -0.2, 0.4], [7.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    relative = torch.randn(3, 7, 3, generator=generator, dtype=torch.float64)
    points = positions[:, None, :] + relative
    expected = initial.index_select(0, torch.tensor([1, 0, 0]))
    torch.testing.assert_close(model(numbers, points, positions), expected)

    with torch.no_grad():
        model.environment_coefficients.normal_(std=0.02, generator=generator)
    actual = model(numbers, points, positions)
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated = model(numbers, points @ rotation, positions @ rotation)
    torch.testing.assert_close(rotated, actual, rtol=3.0e-11, atol=3.0e-11)
    first = torch.autograd.grad(actual.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_element_slot_cell_widths_initialize_to_one() -> None:
    model = ElementSlotCellWidths(torch.tensor([1, 6, 8]), 5).double()
    widths = model(torch.tensor([8, 1, 6, 8]))
    torch.testing.assert_close(widths, torch.ones_like(widths))
    assert sum(parameter.numel() for parameter in model.parameters()) == 15


def _case():
    generator = torch.Generator().manual_seed(913)
    atoms, points, rank, orbitals = 3, 5, 2, 4
    pairs = torch.triu_indices(atoms, atoms)
    base = torch.randn(pairs.shape[1], points, points, generator=generator).double()
    # Enforce transpose consistency between the unordered diagonal blocks.
    diagonal = pairs[0] == pairs[1]
    base[diagonal] = 0.5 * (base[diagonal] + base[diagonal].mT)
    left = torch.randn(atoms, points, rank, generator=generator).double() * 0.1
    right = torch.randn(atoms, points, rank, generator=generator).double() * 0.1
    weights = torch.randn(atoms, points, generator=generator).double()
    chart = torch.randn(atoms, points, orbitals, generator=generator).double()
    return pairs, base, left, right, weights, chart


def test_zero_monopole_modes_make_transform_row_sums_exact() -> None:
    pairs, _base, left, right, _weights, _chart = _case()
    del pairs
    right = monopole_preserving_right_modes(right)
    transform = torch.eye(right.shape[1], dtype=right.dtype)[None] + left @ right.mT
    torch.testing.assert_close(
        transform.sum(dim=-1),
        torch.ones_like(transform[..., 0]),
        rtol=1.0e-13,
        atol=1.0e-13,
    )


def test_low_rank_block_application_matches_explicit_transforms() -> None:
    pairs, base, left, right, weights, _chart = _case()
    actual = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    )
    right_zero = monopole_preserving_right_modes(right)
    transform = torch.eye(base.shape[-1], dtype=base.dtype)[None] + left @ right_zero.mT
    expected = []
    for block, (left_atom, right_atom) in enumerate(pairs.mT.tolist()):
        core = transform[left_atom] @ base[block] @ transform[right_atom].mT
        expected.append(
            weights[left_atom, :, None] * core * weights[right_atom, None, :]
        )
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1.0e-12, atol=1.0e-12)


def test_combined_dualization_matches_explicit_unrestricted_maps() -> None:
    pairs, base, left, right, diagonal, _chart = _case()
    actual = apply_combined_low_rank_dualization(
        base, pairs[0], pairs[1], diagonal, left, right
    )
    transforms = torch.diag_embed(diagonal) + left @ right.mT
    expected = torch.stack(
        [
            transforms[left_atom] @ base[block] @ transforms[right_atom].mT
            for block, (left_atom, right_atom) in enumerate(pairs.mT.tolist())
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)


def test_equiformer_so3_dualizer_is_function_preserving_and_rotation_safe() -> None:
    generator = torch.Generator().manual_seed(4471)
    backbone = _InvariantBackbone()
    model = EquiformerSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=3,
        maximum_angular=2,
        environment_input_channels=5,
        environment_hidden_channels=7,
        backbone=backbone,
    ).double()
    static = SO3InvariantRadialAngularDualizer(
        torch.tensor([1, 6]), radial_channels=3, maximum_angular=2
    ).double()
    with torch.no_grad():
        model.radial_couplings.normal_(std=0.03, generator=generator)
        static.radial_couplings.copy_(model.radial_couplings)
    numbers = torch.tensor([6, 1, 1])
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    relative = torch.randn(3, 8, 3, generator=generator, dtype=torch.float64)
    points = positions[:, None, :] + relative
    expected = static.modes(numbers, points, positions)
    actual = model.modes(numbers, points, positions)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])

    with torch.no_grad():
        model.environment_network[-1].weight.normal_(std=0.01, generator=generator)
    left, right = model.modes(numbers, points, positions)
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    gram = left @ right.mT
    rotated_gram = rotated_left @ rotated_right.mT
    torch.testing.assert_close(rotated_gram, gram, rtol=2.0e-10, atol=2.0e-10)

    live_positions = positions.detach().requires_grad_(True)
    live_points = live_positions[:, None, :] + relative
    live_left, live_right = model.modes(numbers, live_points, live_positions)
    first = torch.autograd.grad(
        (live_left @ live_right.mT).square().sum(),
        live_positions,
        create_graph=True,
    )[0]
    second = torch.autograd.grad(first.square().sum(), live_positions)[0]
    assert torch.isfinite(second).all()


def test_equivariant_equiformer_dualizer_rotates_environment_modes() -> None:
    generator = torch.Generator().manual_seed(4483)
    model = EquivariantEquiformerSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=2,
        maximum_angular=2,
        environment_input_channels=3,
        environment_channels=2,
        backbone=_EquivariantBackbone(),
    ).double()
    static = SO3InvariantRadialAngularDualizer(
        torch.tensor([1, 6]), radial_channels=2, maximum_angular=2
    ).double()
    with torch.no_grad():
        model.radial_couplings.normal_(std=0.02, generator=generator)
        static.radial_couplings.copy_(model.radial_couplings)
    numbers = torch.tensor([6, 1, 1])
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    relative = torch.randn(3, 7, 3, generator=generator, dtype=torch.float64)
    points = positions[:, None, :] + relative
    initial = model.modes(numbers, points, positions)
    expected = static.modes(numbers, points, positions)
    torch.testing.assert_close(
        initial[0] @ initial[1].mT,
        expected[0] @ expected[1].mT,
        rtol=2.0e-10,
        atol=2.0e-10,
    )

    with torch.no_grad():
        for product in model.environment_tensor_products:
            product.weight.normal_(std=0.01, generator=generator)
    left, right = model.modes(numbers, points, positions)
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    torch.testing.assert_close(
        rotated_left @ rotated_right.mT,
        left @ right.mT,
        rtol=3.0e-9,
        atol=3.0e-9,
    )

    live_positions = positions.detach().requires_grad_(True)
    live_points = live_positions[:, None, :] + relative
    live_left, live_right = model.modes(numbers, live_points, live_positions)
    first = torch.autograd.grad(
        (live_left @ live_right.mT).square().sum(),
        live_positions,
        create_graph=True,
    )[0]
    second = torch.autograd.grad(first.square().sum(), live_positions)[0]
    assert torch.isfinite(second).all()


def test_equivariant_equiformer_dualizer_can_condition_both_factors() -> None:
    generator = torch.Generator().manual_seed(9184)
    model = EquivariantEquiformerSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=2,
        maximum_angular=2,
        environment_input_channels=3,
        environment_channels=2,
        condition_right_modes=True,
        backbone=_EquivariantBackbone(),
    ).double()
    numbers = torch.tensor([6, 1, 1])
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    relative = torch.randn(3, 7, 3, generator=generator, dtype=torch.float64)
    points = positions[:, None, :] + relative
    with torch.no_grad():
        model.radial_couplings.normal_(std=0.02, generator=generator)
        for product in model.environment_tensor_products:
            product.weight.normal_(std=0.01, generator=generator)
        for product in model.environment_right_tensor_products:
            product.weight.normal_(std=0.01, generator=generator)
    left, right = model.modes(numbers, points, positions)
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    torch.testing.assert_close(
        rotated_left @ rotated_right.mT,
        left @ right.mT,
        rtol=4.0e-9,
        atol=4.0e-9,
    )

    live_positions = positions.detach().requires_grad_(True)
    live_points = live_positions[:, None, :] + relative
    live_left, live_right = model.modes(numbers, live_points, live_positions)
    first = torch.autograd.grad(
        (live_left @ live_right.mT).square().sum(),
        live_positions,
        create_graph=True,
    )[0]
    second = torch.autograd.grad(first.square().sum(), live_positions)[0]
    assert torch.isfinite(second).all()


def test_message_passing_so3_dualizer_is_solver_free_and_rotation_safe() -> None:
    generator = torch.Generator().manual_seed(4489)
    model = MessagePassingSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=2,
        maximum_angular=2,
        environment_hidden_channels=6,
        environment_radial_channels=4,
        environment_layers=2,
        environment_cutoff_bohr=5.0,
    ).double()
    static = SO3InvariantRadialAngularDualizer(
        torch.tensor([1, 6]), radial_channels=2, maximum_angular=2
    ).double()
    with torch.no_grad():
        model.radial_couplings.normal_(std=0.02, generator=generator)
        static.radial_couplings.copy_(model.radial_couplings)
    numbers = torch.tensor([6, 1, 1])
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    relative = torch.randn(3, 7, 3, generator=generator, dtype=torch.float64)
    points = positions[:, None, :] + relative
    initial = model.modes(numbers, points, positions)
    expected = static.modes(numbers, points, positions)
    torch.testing.assert_close(initial[0], expected[0])
    torch.testing.assert_close(initial[1], expected[1])

    with torch.no_grad():
        model.environment_output.weight.normal_(std=0.01, generator=generator)
    left, right = model.modes(numbers, points, positions)
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    torch.testing.assert_close(
        rotated_left @ rotated_right.mT,
        left @ right.mT,
        rtol=3.0e-10,
        atol=3.0e-10,
    )
    live_positions = positions.detach().requires_grad_(True)
    live_points = live_positions[:, None, :] + relative
    live_left, live_right = model.modes(numbers, live_points, live_positions)
    first = torch.autograd.grad(
        (live_left @ live_right.mT).square().sum(),
        live_positions,
        create_graph=True,
    )[0]
    second = torch.autograd.grad(first.square().sum(), live_positions)[0]
    assert torch.isfinite(second).all()


def test_context_operator_is_energy_derivative_and_hvp_is_self_adjoint() -> None:
    pairs, base, left, right, weights, chart = _case()
    blocks = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    )
    context = AtomLocalDualTHCContext(chart, blocks, pairs[0], pairs[1])
    generator = torch.Generator().manual_seed(1703)
    raw = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    density = (0.5 * (raw + raw.mT)).requires_grad_(True)
    energy = context.energy(density, density)
    (gradient,) = torch.autograd.grad(energy, density)
    operator, _ = context.operator(density.detach(), density.detach())
    # Both spin channels receive the same tensor object in energy(), so the
    # derivative with respect to that object contains both equal contributions.
    torch.testing.assert_close(gradient, 2.0 * operator, rtol=1.0e-11, atol=1.0e-11)

    u = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    v = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    u = 0.5 * (u + u.mT)
    v = 0.5 * (v + v.mT)
    hu, _ = context.response_action(u, torch.zeros_like(u))
    hv, _ = context.response_action(v, torch.zeros_like(v))
    torch.testing.assert_close(
        torch.sum(u * hv), torch.sum(v * hu), rtol=1.0e-11, atol=1.0e-11
    )
    hu_protocol, _ = context.response_action(
        density.detach(), density.detach(), u, torch.zeros_like(u)
    )
    torch.testing.assert_close(hu_protocol, hu)
    context.assert_integral_free()


def test_high_precision_energy_reduction_preserves_native_operator() -> None:
    pairs, base, left, right, weights, chart = _case()
    blocks = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    ).float()
    chart = chart.float()
    ordinary = AtomLocalDualTHCContext(
        chart, blocks, pairs[0], pairs[1], high_precision_energy_reduction=False
    )
    authority = AtomLocalDualTHCContext(
        chart, blocks, pairs[0], pairs[1], high_precision_energy_reduction=True
    )
    generator = torch.Generator().manual_seed(1771)
    raw = torch.randn(4, 4, generator=generator, dtype=torch.float32)
    density = (0.5 * (raw + raw.mT)).requires_grad_(True)
    zero = torch.zeros_like(density)

    ordinary_energy, ordinary_operator, _ = ordinary.energy_operator(density, zero)
    authority_energy, authority_operator, _ = authority.energy_operator(density, zero)
    assert ordinary_energy.dtype == torch.float32
    assert authority_energy.dtype == torch.float64
    assert authority_operator.dtype == torch.float32
    torch.testing.assert_close(authority_operator, ordinary_operator)
    torch.testing.assert_close(
        authority_energy.float(), ordinary_energy, rtol=2.0e-6, atol=2.0e-6
    )

    (gradient,) = torch.autograd.grad(authority_energy, density)
    torch.testing.assert_close(gradient, authority_operator, rtol=3.0e-6, atol=3.0e-6)


def test_one_sided_tda_action_matches_global_thc_map_and_local_executor() -> None:
    pairs, base, left, right, weights, chart = _case()
    active = torch.tensor(
        [
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ]
    )
    chart = chart * active[:, None, :]
    blocks = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    )
    dense = AtomLocalDualTHCContext(
        chart, blocks, pairs[0], pairs[1], block_chunk_size=3
    )
    local = LocalAOAtomLocalDualTHCContext.from_dense(
        dense, active, block_chunk_size=3
    )
    generator = torch.Generator().manual_seed(1811)
    direction = torch.randn(2, 4, 4, generator=generator, dtype=torch.float64)
    zero = torch.zeros_like(direction)

    global_chart = chart.reshape(-1, chart.shape[-1])
    points = chart.shape[1]
    global_core = blocks.new_zeros(
        chart.shape[0] * points, chart.shape[0] * points
    )
    for block, (left_atom, right_atom) in enumerate(pairs.mT.tolist()):
        left_slice = slice(left_atom * points, (left_atom + 1) * points)
        right_slice = slice(right_atom * points, (right_atom + 1) * points)
        global_core[left_slice, right_slice] = blocks[block]
        if left_atom != right_atom:
            global_core[right_slice, left_slice] = blocks[block].mT
    gamma = torch.einsum("pi,...ij,qj->...pq", global_chart, direction, global_chart)
    expected = -torch.einsum(
        "pi,...pq,pq,qj->...ij",
        global_chart,
        gamma,
        global_core,
        global_chart,
    )

    for context in (dense, local):
        actual, beta = context.one_sided_response_action(direction, zero)
        torch.testing.assert_close(actual, expected, rtol=3.0e-12, atol=3.0e-12)
        torch.testing.assert_close(beta, torch.zeros_like(beta))

        left_orbitals = torch.randn(
            4, 2, generator=generator, dtype=torch.float64
        )
        right_orbitals = torch.randn(
            4, 3, generator=generator, dtype=torch.float64
        )
        projected, projected_beta = context.projected_one_sided_response_action(
            direction,
            zero,
            left_orbitals=left_orbitals,
            right_orbitals=right_orbitals,
        )
        torch.testing.assert_close(
            projected,
            left_orbitals.mT @ expected @ right_orbitals,
            rtol=4.0e-12,
            atol=4.0e-12,
        )
        torch.testing.assert_close(projected_beta, torch.zeros_like(projected_beta))

        symmetric = 0.5 * (direction + direction.mT)
        symmetric_action, _ = context.response_action(symmetric, zero)
        oriented_action, _ = context.one_sided_response_action(symmetric, zero)
        torch.testing.assert_close(
            oriented_action, symmetric_action, rtol=3.0e-12, atol=3.0e-12
        )
        projected_symmetric, _ = context.projected_response_action(
            symmetric,
            zero,
            left_orbitals=left_orbitals,
            right_orbitals=right_orbitals,
        )
        torch.testing.assert_close(
            projected_symmetric,
            left_orbitals.mT @ symmetric_action @ right_orbitals,
            rtol=4.0e-12,
            atol=4.0e-12,
        )


def test_chunked_context_preserves_batched_energy_operator_and_first_derivatives() -> None:
    pairs, base, left, right, weights, chart = _case()
    generator = torch.Generator().manual_seed(1704)
    raw_alpha = torch.randn(2, 4, 4, generator=generator, dtype=torch.float64)
    raw_beta = torch.randn(2, 4, 4, generator=generator, dtype=torch.float64)
    alpha = 0.5 * (raw_alpha + raw_alpha.mT)
    beta = 0.5 * (raw_beta + raw_beta.mT)

    def evaluate(chunk_size: int):
        local_chart = chart.clone().requires_grad_(True)
        local_blocks = apply_low_rank_dualization(
            base, pairs[0], pairs[1], left, right, weights
        ).detach().requires_grad_(True)
        local_alpha = alpha.clone().requires_grad_(True)
        local_beta = beta.clone().requires_grad_(True)
        context = AtomLocalDualTHCContext(
            local_chart,
            local_blocks,
            pairs[0],
            pairs[1],
            block_chunk_size=chunk_size,
        )
        energy, operator_alpha, operator_beta = context.energy_operator(
            local_alpha, local_beta
        )
        gradients = torch.autograd.grad(
            energy.sum(), (local_chart, local_blocks, local_alpha, local_beta)
        )
        return energy, operator_alpha, operator_beta, gradients

    reference = evaluate(1)
    chunked = evaluate(4)
    for actual, expected in zip(chunked[:3], reference[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2.0e-12, atol=2.0e-12)
    for actual, expected in zip(chunked[3], reference[3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=3.0e-12, atol=3.0e-12)


def test_local_ao_context_matches_zero_masked_dense_context_and_derivatives() -> None:
    pairs, base, left, right, weights, chart = _case()
    generator = torch.Generator().manual_seed(1714)
    # Give each atom a different compact AO support, including overlapping
    # supports, so both padding and accumulated Fock scatters are exercised.
    active = torch.tensor(
        [
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ]
    )
    chart = chart * active[:, None, :]
    blocks = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    ).detach()
    raw_alpha = torch.randn(2, 4, 4, generator=generator, dtype=torch.float64)
    raw_beta = torch.randn(2, 4, 4, generator=generator, dtype=torch.float64)
    alpha = 0.5 * (raw_alpha + raw_alpha.mT)
    beta = 0.5 * (raw_beta + raw_beta.mT)

    def evaluate(local: bool):
        local_chart = chart.clone().requires_grad_(True)
        local_blocks = blocks.clone().requires_grad_(True)
        local_alpha = alpha.clone().requires_grad_(True)
        local_beta = beta.clone().requires_grad_(True)
        dense = AtomLocalDualTHCContext(
            local_chart, local_blocks, pairs[0], pairs[1], block_chunk_size=3
        )
        context = (
            LocalAOAtomLocalDualTHCContext.from_dense(
                dense, active, block_chunk_size=3
            )
            if local
            else dense
        )
        energy, operator_alpha, operator_beta = context.energy_operator(
            local_alpha, local_beta
        )
        gradients = torch.autograd.grad(
            energy.sum(), (local_chart, local_blocks, local_alpha, local_beta)
        )
        return energy, operator_alpha, operator_beta, gradients

    dense = evaluate(False)
    local = evaluate(True)
    for actual, expected in zip(local[:3], dense[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=3.0e-12, atol=3.0e-12)
    # Removed chart columns are structural zeros: their upstream cutoff also
    # has zero derivative.  Compare active chart derivatives and every other
    # derivative without modification.
    torch.testing.assert_close(
        local[3][0], dense[3][0] * active[:, None, :], rtol=4.0e-12, atol=4.0e-12
    )
    for actual, expected in zip(local[3][1:], dense[3][1:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=4.0e-12, atol=4.0e-12)


def test_inference_thc_boundary_matches_generic_values_and_first_derivatives() -> None:
    pairs, base, left, right, weights, chart = _case()
    generator = torch.Generator().manual_seed(1705)
    raw_alpha = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    raw_beta = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    alpha = 0.5 * (raw_alpha + raw_alpha.mT)
    beta = 0.5 * (raw_beta + raw_beta.mT)
    blocks = apply_low_rank_dualization(
        base, pairs[0], pairs[1], left, right, weights
    ).detach()

    def evaluate(inference: bool):
        local_chart = chart.clone().requires_grad_(True)
        local_blocks = blocks.clone().requires_grad_(True)
        local_alpha = alpha.clone().requires_grad_(True)
        local_beta = beta.clone().requires_grad_(True)
        context = AtomLocalDualTHCContext(
            local_chart,
            local_blocks,
            pairs[0],
            pairs[1],
            block_chunk_size=4,
        )
        method = (
            context.inference_energy_operator
            if inference
            else context.energy_operator
        )
        energy, operator_alpha, operator_beta = method(local_alpha, local_beta)
        gradients = torch.autograd.grad(
            energy, (local_chart, local_blocks, local_alpha, local_beta)
        )
        return energy, operator_alpha, operator_beta, gradients

    generic = evaluate(False)
    inference = evaluate(True)
    for actual, expected in zip(inference[:3], generic[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=3.0e-12, atol=3.0e-12)
    for actual, expected in zip(inference[3], generic[3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=4.0e-12, atol=4.0e-12)


def test_element_shared_dualizer_is_identity_at_initialization() -> None:
    model = ElementSharedLowRankDualizer(
        torch.tensor([1, 6, 8]), 7, 3, seed=12
    ).double()
    transform = model.transforms(torch.tensor([8, 1, 6, 8]))
    torch.testing.assert_close(
        transform,
        torch.eye(7, dtype=torch.float64)[None].expand(4, -1, -1),
    )


def test_per_atom_oracle_is_identity_initialized_and_monopole_preserving() -> None:
    model = PerAtomLowRankDualizer(4, 7, 3, seed=19).double()
    transform = model.transforms()
    torch.testing.assert_close(
        transform,
        torch.eye(7, dtype=torch.float64)[None].expand(4, -1, -1),
    )
    with torch.no_grad():
        model.left_modes.normal_()
        model.right_modes.normal_()
    transform = model.transforms()
    torch.testing.assert_close(
        transform.sum(dim=-1),
        torch.ones_like(transform[..., 0]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_so3_radial_angular_dualizer_is_rotation_equivariant() -> None:
    model = SO3InvariantRadialAngularDualizer(
        torch.tensor([1, 6]), radial_channels=3, maximum_angular=2
    ).double()
    generator = torch.Generator().manual_seed(812)
    with torch.no_grad():
        model.radial_couplings.normal_(generator=generator)
    points = torch.randn(2, 11, 3, generator=generator, dtype=torch.float64)
    positions = torch.randn(2, 3, generator=generator, dtype=torch.float64)
    # A proper orthogonal matrix obtained without an external SO(3) package.
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    left, right = model.modes(torch.tensor([6, 1]), points, positions)
    rotated_left, rotated_right = model.modes(
        torch.tensor([6, 1]), points @ rotation, positions @ rotation
    )
    transform = left @ monopole_preserving_right_modes(right).mT
    rotated_transform = rotated_left @ monopole_preserving_right_modes(
        rotated_right
    ).mT
    torch.testing.assert_close(rotated_transform, transform, rtol=2.0e-11, atol=2.0e-11)


def test_environment_so3_dualizer_is_rotation_equivariant_and_geometry_live() -> None:
    model = EnvironmentSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=2,
        maximum_angular=2,
        environment_radial_channels=4,
        environment_hidden_channels=8,
    ).double()
    generator = torch.Generator().manual_seed(992)
    with torch.no_grad():
        model.radial_couplings.normal_(generator=generator)
        model.environment_network[-1].weight.normal_(generator=generator)
        model.environment_network[-1].bias.normal_(generator=generator)
    points = torch.randn(3, 9, 3, generator=generator, dtype=torch.float64)
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64).requires_grad_(True)
    numbers = torch.tensor([6, 1, 1])
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    left, right = model.modes(numbers, points, positions)
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    transform = left @ monopole_preserving_right_modes(right).mT
    rotated_transform = rotated_left @ monopole_preserving_right_modes(
        rotated_right
    ).mT
    torch.testing.assert_close(rotated_transform, transform, rtol=3.0e-11, atol=3.0e-11)
    first = torch.autograd.grad(transform.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_neighbor_field_dualizer_is_rotation_equivariant_and_geometry_live() -> None:
    model = NeighborFieldSO3RadialAngularDualizer(
        torch.tensor([1, 6]),
        radial_channels=2,
        maximum_angular=2,
        environment_radial_channels=3,
        environment_hidden_channels=6,
        neighbor_field_channels=3,
        neighbor_field_cutoff_bohr=4.0,
    ).double()
    generator = torch.Generator().manual_seed(1881)
    with torch.no_grad():
        model.radial_couplings.normal_(generator=generator)
        model.neighbor_field_couplings.normal_(std=0.02, generator=generator)
    positions = torch.randn(3, 3, generator=generator, dtype=torch.float64).requires_grad_(True)
    points = positions[:, None, :] + torch.randn(
        3, 9, 3, generator=generator, dtype=torch.float64
    )
    numbers = torch.tensor([6, 1, 1])
    raw = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    left, right = model.modes(numbers, points, positions)
    rotated_left, rotated_right = model.modes(
        numbers, points @ rotation, positions @ rotation
    )
    transform = left @ monopole_preserving_right_modes(right).mT
    rotated_transform = rotated_left @ monopole_preserving_right_modes(
        rotated_right
    ).mT
    torch.testing.assert_close(rotated_transform, transform, rtol=4.0e-11, atol=4.0e-11)
    first = torch.autograd.grad(transform.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_pair_local_radial_core_scale_is_identity_symmetric_and_local() -> None:
    model = PairLocalRadialCoreScale(
        torch.tensor([1, 6]),
        radial_channels=5,
        hidden_channels=8,
        cutoff_bohr=4.0,
    ).double()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, -0.3, 0.4], [8.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    numbers = torch.tensor([6, 1, 1])
    left = torch.tensor([0, 0, 0, 1])
    right = torch.tensor([0, 1, 2, 0])
    initial = model(numbers, positions, left, right)
    torch.testing.assert_close(initial, torch.ones_like(initial))
    with torch.no_grad():
        model.network[-1].weight.normal_()
        model.network[-1].bias.fill_(0.2)
    scale = model(numbers, positions, left, right)
    reverse = model(numbers, positions, right, left)
    torch.testing.assert_close(scale, reverse)
    assert scale[0] == 1.0
    assert scale[2] == 1.0
    first = torch.autograd.grad(scale.sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_pair_local_so3_core_correction_is_rotation_safe_local_and_live() -> None:
    model = PairLocalSO3CoreCorrection(
        torch.tensor([1, 6]),
        mode_radial_channels=2,
        maximum_angular=2,
        separation_radial_channels=4,
        cutoff_bohr=4.0,
    ).double()
    generator = torch.Generator().manual_seed(471)
    with torch.no_grad():
        model.coefficients.normal_(std=0.02, generator=generator)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.3, -0.2, 0.4], [7.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    relative = torch.randn(3, 8, 3, dtype=torch.float64, generator=generator)
    points = positions[:, None, :] + relative
    weights = torch.rand(3, 8, dtype=torch.float64, generator=generator)
    numbers = torch.tensor([6, 1, 1])
    left = torch.tensor([0, 0, 0, 1])
    right = torch.tensor([0, 1, 2, 0])
    correction = model(numbers, positions, points, left, right, weights)
    reverse = model(numbers, positions, points, right, left, weights)
    torch.testing.assert_close(correction, reverse.mT)
    torch.testing.assert_close(correction[0], torch.zeros_like(correction[0]))
    torch.testing.assert_close(correction[2], torch.zeros_like(correction[2]))
    raw = torch.randn(3, 3, dtype=torch.float64, generator=generator)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated = model(
        numbers,
        positions @ rotation,
        points @ rotation,
        left,
        right,
        weights,
    )
    torch.testing.assert_close(rotated, correction, rtol=3.0e-11, atol=3.0e-11)
    first = torch.autograd.grad(correction.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_pair_local_axial_core_correction_is_rotation_safe_local_and_live() -> None:
    model = PairLocalAxialCoreCorrection(
        torch.tensor([1, 6]),
        mode_radial_channels=2,
        axial_angular_channels=3,
        separation_radial_channels=4,
        cutoff_bohr=4.0,
    ).double()
    generator = torch.Generator().manual_seed(931)
    with torch.no_grad():
        model.coefficients.normal_(std=0.02, generator=generator)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.3, -0.2, 0.4], [7.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    points = positions[:, None, :] + torch.randn(
        3, 8, 3, dtype=torch.float64, generator=generator
    )
    weights = torch.rand(3, 8, dtype=torch.float64, generator=generator)
    numbers = torch.tensor([6, 1, 1])
    left = torch.tensor([0, 0, 0, 1])
    right = torch.tensor([0, 1, 2, 0])
    correction = model(numbers, positions, points, left, right, weights)
    reverse = model(numbers, positions, points, right, left, weights)
    torch.testing.assert_close(correction, reverse.mT)
    torch.testing.assert_close(correction[0], torch.zeros_like(correction[0]))
    torch.testing.assert_close(correction[2], torch.zeros_like(correction[2]))
    raw = torch.randn(3, 3, dtype=torch.float64, generator=generator)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated = model(
        numbers,
        positions @ rotation,
        points @ rotation,
        left,
        right,
        weights,
    )
    torch.testing.assert_close(rotated, correction, rtol=3.0e-11, atol=3.0e-11)
    first = torch.autograd.grad(correction.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()


def test_environment_pair_axial_core_is_symmetric_rotation_safe_and_live() -> None:
    model = EnvironmentPairLocalAxialCoreCorrection(
        torch.tensor([1, 6]),
        mode_radial_channels=2,
        axial_angular_channels=3,
        matrix_basis_channels=4,
        separation_radial_channels=3,
        environment_radial_channels=3,
        hidden_channels=8,
        cutoff_bohr=4.0,
        environment_cutoff_bohr=5.0,
        seed=17,
    ).double()
    generator = torch.Generator().manual_seed(1117)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.3, -0.2, 0.4], [7.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    points = positions[:, None, :] + torch.randn(
        3, 8, 3, dtype=torch.float64, generator=generator
    )
    weights = torch.rand(3, 8, dtype=torch.float64, generator=generator)
    numbers = torch.tensor([6, 1, 1])
    left = torch.tensor([0, 0, 0, 1])
    right = torch.tensor([0, 1, 2, 0])
    initial = model(numbers, positions, points, left, right, weights)
    torch.testing.assert_close(initial, torch.zeros_like(initial))
    with torch.no_grad():
        model.coefficient_network[-1].weight.normal_(std=0.03, generator=generator)
        model.coefficient_network[-1].bias.normal_(std=0.03, generator=generator)
    correction = model(numbers, positions, points, left, right, weights)
    reverse = model(numbers, positions, points, right, left, weights)
    torch.testing.assert_close(correction, reverse.mT, rtol=3.0e-11, atol=3.0e-11)
    torch.testing.assert_close(correction[0], torch.zeros_like(correction[0]))
    torch.testing.assert_close(correction[2], torch.zeros_like(correction[2]))
    raw = torch.randn(3, 3, dtype=torch.float64, generator=generator)
    rotation, _ = torch.linalg.qr(raw)
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0].neg_()
    rotated = model(
        numbers,
        positions @ rotation,
        points @ rotation,
        left,
        right,
        weights,
    )
    torch.testing.assert_close(rotated, correction, rtol=4.0e-11, atol=4.0e-11)
    first = torch.autograd.grad(correction.square().sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), positions)[0]
    assert torch.isfinite(second).all()
