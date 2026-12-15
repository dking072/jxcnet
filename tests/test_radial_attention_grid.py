from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from model.pbe_operator.adaptive_quadrature_v3 import (
    ClassicalGridTemplate,
)
from model.pbe_operator.classical_grid_rules import (
    classical_rule_ladder,
)
from model.pbe_operator.radial_attention_grid import (
    ConsistentLebedevGridTemplate,
    GridPooledResidualEnergy,
    LocalAngularPointCommunication,
    RadialAttentionGridConfig,
    RadialAttentionGridController,
    RadialSpokeAttention,
    ResidualXCMeasureHead,
    SmoothMonotoneSpokeRetraction,
    monotone_node_derivatives,
)


class _AllLayerDummy(nn.Module):
    feature_widths = (4, 3)
    l_max = 1
    layer_count = 2

    def __init__(self) -> None:
        super().__init__()
        self.layer_scales = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(0.11)),
                nn.Parameter(torch.tensor(0.17)),
            ]
        )

    def all_layer_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        del atomic_numbers
        batch, atoms = positions_bohr.shape[:2]
        scalar_seed = (
            positions_bohr.square().sum(dim=-1, keepdim=True) + 0.3
        )
        rows = []
        for scale in self.layer_scales:
            scalar = (
                scale
                * scalar_seed[..., None]
                .expand(batch, atoms, 4, 1)
            )
            vector = (
                scale
                * (positions_bohr + 0.2)[:, :, None, :]
                .expand(batch, atoms, 3, 3)
            )
            rows.append([scalar, vector])
        return rows


@pytest.fixture(scope="module")
def hydrogen_grid():
    from pyscf import gto

    molecule = gto.M(
        atom="H 0 0 0; H 0 0 0.75",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    rule = {
        value.name: value
        for value in classical_rule_ladder()
    }["r7-screen-heavy20-h8-a50"]
    return molecule, rule


def _config() -> RadialAttentionGridConfig:
    return RadialAttentionGridConfig(
        feature_widths=(4, 3),
        nequip_layers=2,
        scalar_compression=3,
        norm_compression=2,
        projection_compression=2,
        radial_rbf_channels=4,
        bond_rbf_channels=3,
        bond_legendre_degree=3,
        bond_channels=4,
        hidden_channels=16,
        attention_layers=2,
        attention_heads=4,
        attention_expansion=2,
        relative_rbf_channels=4,
    )


def _controller(hydrogen_grid):
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    return (
        template,
        RadialAttentionGridController(
            template,
            _config(),
            backbone=_AllLayerDummy(),
        ),
    )


def test_consistent_template_is_exact_parent_without_duplicate_tokens(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    parent = ClassicalGridTemplate(molecule, rule)
    template = ConsistentLebedevGridTemplate(molecule, rule)
    torch.testing.assert_close(
        template.offsets,
        parent.offsets,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        template.raw_weights,
        parent.raw_weights,
        rtol=0.0,
        atol=0.0,
    )
    assert template.point_index.shape == (2, 50, 8)
    physical = template.point_index[template.structured_valid_mask]
    torch.testing.assert_close(
        physical.sort().values,
        torch.arange(template.points),
    )


def test_zero_radius_head_exactly_reproduces_parent_grid(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    positions = torch.as_tensor(
        hydrogen_grid[0].atom_coords(),
        dtype=torch.float64,
    )
    coordinates, weights, diagnostics = controller(
        positions,
        template,
    )
    reference = positions[template.parent_atoms] + template.offsets
    torch.testing.assert_close(
        coordinates,
        reference,
        rtol=0.0,
        atol=2.0e-14,
    )
    torch.testing.assert_close(
        weights,
        template.raw_weights,
        rtol=0.0,
        atol=2.0e-14,
    )
    torch.testing.assert_close(
        diagnostics["radial_jacobian"],
        torch.ones_like(template.raw_weights),
        rtol=0.0,
        atol=2.0e-13,
    )
    assert not any(
        "frame" in name
        for name, _parameter in controller.named_parameters()
    )
    assert not hasattr(controller, "weight_head")


def test_baseline_and_geometry_transport_are_positive_and_compose(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    with torch.no_grad():
        controller.baseline.base_preincrement.add_(
            torch.linspace(
                -0.01,
                0.01,
                template.maximum_shells,
                dtype=torch.float64,
            )
        )
    baseline = controller.baseline.radii()
    derivative = controller.baseline.node_derivatives()
    by_atom = baseline[template.atom_element_indices]
    final = by_atom[None, :, None, :].expand(
        1,
        len(template.atomic_numbers),
        template.maximum_directions,
        template.maximum_shells,
    ).clone()
    ramp = torch.linspace(
        0.0,
        0.01,
        template.maximum_shells,
        dtype=torch.float64,
    )
    final = final + ramp
    weights, jacobian, diagnostics = controller.weight_builder(
        baseline,
        derivative,
        final,
    )
    assert bool(
        (
            final[..., 1:] - final[..., :-1]
            > 0.0
        ).all()
    )
    assert bool(
        (
            weights[template.structured_valid_mask[None]] > 0.0
        ).all()
    )
    assert bool(
        (
            jacobian[template.structured_valid_mask[None]] > 0.0
        ).all()
    )
    assert float(
        diagnostics["maximum_composed_transport_error"]
    ) < 1.0e-12


def test_smooth_retraction_orders_crossed_proposals_and_is_differentiable():
    proposals = torch.tensor(
        [[0.2, 0.1, 0.45, 0.44]],
        dtype=torch.float64,
        requires_grad=True,
    )
    retraction = SmoothMonotoneSpokeRetraction(
        gap_epsilon=1.0e-6,
        temperature=1.0e-3,
    )
    final, diagnostics = retraction(proposals)
    assert bool((final[:, 1:] - final[:, :-1] > 0.0).all())
    assert bool((final[:, :1] > 0.0).all())
    assert float(diagnostics["retraction_maximum"]) > 0.0
    final.square().sum().backward()
    assert proposals.grad is not None
    assert bool(torch.isfinite(proposals.grad).all())


def test_bounded_retraction_enforces_interval_stretch_and_is_differentiable():
    baseline = torch.tensor(
        [0.1, 0.2, 0.5, 1.0],
        dtype=torch.float64,
    )
    proposals = torch.tensor(
        [[0.1, 0.105, 1.3, 1.31]],
        dtype=torch.float64,
        requires_grad=True,
    )
    retraction = SmoothMonotoneSpokeRetraction(
        gap_epsilon=1.0e-10,
        temperature=1.0e-8,
        minimum_interval_stretch=0.25,
        maximum_interval_stretch=4.0,
    )
    final, _ = retraction(
        proposals,
        baseline_radii=baseline,
    )
    stretch = torch.cat(
        (
            final[..., :1] / baseline[:1],
            (
                final[..., 1:] - final[..., :-1]
            )
            / (baseline[1:] - baseline[:-1]),
        ),
        dim=-1,
    )
    assert float(stretch.min()) >= 0.25
    assert float(stretch.max()) <= 4.0
    final.square().sum().backward()
    assert proposals.grad is not None
    assert bool(torch.isfinite(proposals.grad).all())


def test_promolecular_point_features_are_finite_and_translation_invariant(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    controller = RadialAttentionGridController(
        template,
        replace(_config(), point_feature_mode="promolecular"),
        backbone=_AllLayerDummy(),
    )
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )
    radii = controller.baseline.radii()[
        template.atom_element_indices
    ]
    first = controller.point_encoder._promolecular_features(
        positions[None],
        radii,
    )
    shift = torch.tensor([1.2, -0.7, 0.3], dtype=torch.float64)
    second = controller.point_encoder._promolecular_features(
        (positions + shift)[None],
        radii,
    )
    assert bool(torch.isfinite(first).all())
    torch.testing.assert_close(first, second, atol=2.0e-5, rtol=2.0e-5)


def test_teacher_point_features_are_density_frozen_but_geometry_live(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    controller = RadialAttentionGridController(
        template,
        replace(_config(), point_feature_mode="teacher"),
        backbone=_AllLayerDummy(),
    )
    with torch.no_grad():
        nn.init.normal_(controller.radius_head.linear.weight, std=1.0e-3)
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    ).requires_grad_(True)
    orbitals = molecule.nao_nr()
    p_alpha = torch.eye(
        orbitals,
        dtype=torch.float64,
        requires_grad=True,
    )
    p_beta = (
        0.8 * torch.eye(orbitals, dtype=torch.float64)
    ).requires_grad_(True)
    previous = controller.set_teacher_density_context(
        p_alpha,
        p_beta,
    )
    try:
        coordinates, weights, _ = controller(positions, template)
    finally:
        controller.restore_teacher_density_context(previous)
    loss = coordinates.square().mean() + weights.square().mean()
    loss.backward()
    assert positions.grad is not None
    assert bool(torch.isfinite(positions.grad).all())
    assert p_alpha.grad is None
    assert p_beta.grad is None
    assert controller.point_encoder.point_feature_encoder[0].weight.grad is not None


def test_frame_batch_matches_independent_controller_execution(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    with torch.no_grad():
        nn.init.normal_(
            controller.radius_head.linear.weight,
            std=2.0e-3,
        )
    first = torch.as_tensor(
        hydrogen_grid[0].atom_coords(),
        dtype=torch.float64,
    )
    second = first + torch.tensor(
        [[0.01, -0.02, 0.0], [-0.01, 0.01, 0.02]],
        dtype=torch.float64,
    )
    batched_coordinates, batched_weights, _ = controller(
        torch.stack((first, second)),
        template,
    )
    rows = [controller(value, template) for value in (first, second)]
    torch.testing.assert_close(
        batched_coordinates,
        torch.stack([row[0] for row in rows]),
        rtol=2.0e-6,
        atol=2.0e-10,
    )
    torch.testing.assert_close(
        batched_weights,
        torch.stack([row[1] for row in rows]),
        rtol=2.0e-6,
        atol=2.0e-10,
    )


def test_radial_attention_is_spoke_permutation_equivariant() -> None:
    torch.manual_seed(17)
    config = _config()
    attention = RadialSpokeAttention(
        config,
        maximum_radius=5.0,
    )
    tokens = torch.randn(7, 5, config.hidden_channels)
    radii = torch.linspace(0.1, 2.0, 5).expand(7, -1)
    valid = torch.ones(7, 5, dtype=torch.bool)
    permutation = torch.tensor([4, 0, 6, 2, 5, 1, 3])
    expected, _ = attention(tokens, radii, valid)
    actual, _ = attention(
        tokens[permutation],
        radii[permutation],
        valid[permutation],
    )
    torch.testing.assert_close(actual, expected[permutation])


def test_angular_graph_uses_nearest_nonself_lebedev_directions(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    config = replace(_config(), angular_neighbors=8)
    communication = LocalAngularPointCommunication(template, config)
    assert len(communication.layers) == config.attention_layers
    for atom in range(len(template.atomic_numbers)):
        element = int(template.atom_element_indices[atom])
        count = int(template.element_direction_counts[element])
        graph = communication.neighbor_indices[atom, :count]
        valid = communication.neighbor_valid[atom, :count]
        assert bool(valid.all())
        assert not bool(
            (
                graph
                == torch.arange(count, device=graph.device)[:, None]
            ).any()
        )
        directions = template.lebedev_directions[element, :count]
        cosine = directions @ directions.mT
        cosine.fill_diagonal_(torch.finfo(cosine.dtype).min)
        expected = torch.topk(
            cosine,
            k=config.angular_neighbors,
            dim=-1,
            largest=True,
            sorted=True,
        ).indices
        torch.testing.assert_close(graph, expected)


def test_local_angular_communication_is_direction_permutation_equivariant(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    config = replace(
        _config(),
        attention_layers=1,
        angular_neighbors=4,
    )
    communication = LocalAngularPointCommunication(template, config)
    with torch.no_grad():
        nn.init.normal_(
            communication.layers[0].output.weight,
            std=1.0e-2,
        )
    tokens = torch.randn(
        2,
        len(template.atomic_numbers),
        template.maximum_directions,
        template.maximum_shells,
        config.hidden_channels,
    )
    expected, _ = communication.forward_layer(
        0,
        tokens,
        template.structured_valid_mask,
    )
    permutation = torch.arange(
        template.maximum_directions - 1,
        -1,
        -1,
    )
    old_to_new = torch.empty_like(permutation)
    old_to_new[permutation] = torch.arange(
        len(permutation),
        device=permutation.device,
    )
    permuted = copy.deepcopy(communication)
    permuted.neighbor_indices.copy_(
        old_to_new[
            communication.neighbor_indices[:, permutation]
        ]
    )
    permuted.neighbor_valid.copy_(
        communication.neighbor_valid[:, permutation]
    )
    permuted.neighbor_cosines.copy_(
        communication.neighbor_cosines[:, permutation]
    )
    actual, _ = permuted.forward_layer(
        0,
        tokens[:, :, permutation],
        template.structured_valid_mask[:, permutation],
    )
    torch.testing.assert_close(
        actual,
        expected[:, :, permutation],
        rtol=1.0e-5,
        atol=1.0e-6,
    )


def test_zero_initialized_angular_lift_preserves_a0_map(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    torch.manual_seed(29)
    a0 = RadialAttentionGridController(
        template,
        _config(),
        backbone=_AllLayerDummy(),
    )
    with torch.no_grad():
        nn.init.normal_(a0.radius_head.linear.weight, std=2.0e-3)
    torch.manual_seed(31)
    a1 = RadialAttentionGridController(
        template,
        replace(_config(), angular_neighbors=8),
        backbone=_AllLayerDummy(),
    )
    incompatible = a1.load_state_dict(a0.state_dict(), strict=False)
    assert incompatible.missing_keys
    assert all(
        name.startswith("angular_communication.layers.")
        for name in incompatible.missing_keys
    )
    assert not incompatible.unexpected_keys
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )
    a0_coordinates, a0_weights, _ = a0(positions, template)
    a1_coordinates, a1_weights, diagnostics = a1(positions, template)
    torch.testing.assert_close(
        a1_coordinates,
        a0_coordinates,
        rtol=0.0,
        atol=2.0e-14,
    )
    torch.testing.assert_close(
        a1_weights,
        a0_weights,
        rtol=0.0,
        atol=2.0e-14,
    )
    assert diagnostics["angular_attention_entropy"].shape == (
        _config().attention_layers,
        _config().angular_heads,
    )


def test_angular_controller_has_finite_force_parameter_derivatives(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    controller = RadialAttentionGridController(
        template,
        replace(_config(), angular_neighbors=8),
        backbone=_AllLayerDummy(),
    )
    with torch.no_grad():
        nn.init.normal_(controller.radius_head.linear.weight, std=2.0e-3)
        for layer in controller.angular_communication.layers:
            nn.init.normal_(layer.output.weight, std=1.0e-2)
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    ).requires_grad_(True)
    coordinates, weights, diagnostics = controller(
        positions,
        template,
    )
    energy = coordinates.square().mean() + weights.square().mean()
    force = -torch.autograd.grad(
        energy,
        positions,
        create_graph=True,
    )[0]
    force.square().mean().backward()
    angular_gradients = [
        parameter.grad
        for parameter in controller.angular_communication.parameters()
        if parameter.requires_grad
    ]
    assert angular_gradients
    assert all(value is not None for value in angular_gradients)
    assert all(
        bool(torch.isfinite(value).all())
        for value in angular_gradients
        if value is not None
    )
    assert any(
        bool((value.abs() > 0.0).any())
        for value in angular_gradients
        if value is not None
    )
    assert bool(
        torch.isfinite(
            diagnostics["point_state_angular_variance"]
        )
    )
    assert bool(
        torch.isfinite(
            diagnostics["point_state_radial_variance"]
        )
    )


@pytest.mark.parametrize(
    ("mode", "minimum", "maximum"),
    (
        ("unbounded", 0.5, 2.0),
        ("bounded", 0.5, 2.0),
        ("bounded", 0.25, 4.0),
    ),
)
def test_residual_xc_measure_head_is_identity_initialized_and_positive(
    mode: str,
    minimum: float,
    maximum: float,
) -> None:
    head = ResidualXCMeasureHead(
        16,
        mode=mode,
        minimum=minimum,
        maximum=maximum,
    )
    tokens = torch.randn(2, 7, 16)
    ratio, logits = head(tokens)
    torch.testing.assert_close(logits, torch.zeros_like(logits))
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    with torch.no_grad():
        nn.init.normal_(head.linear.weight, std=0.2)
    ratio, _ = head(tokens)
    assert bool((ratio > 0.0).all())
    if mode == "bounded":
        assert float(ratio.min()) >= minimum
        assert float(ratio.max()) <= maximum


def test_residual_xc_measure_is_separate_from_transport_pooling_measure(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    torch.manual_seed(41)
    position_only = RadialAttentionGridController(
        template,
        replace(_config(), angular_neighbors=8),
        backbone=_AllLayerDummy(),
    )
    with torch.no_grad():
        nn.init.normal_(
            position_only.radius_head.linear.weight,
            std=2.0e-3,
        )
    reweighted = RadialAttentionGridController(
        template,
        replace(
            _config(),
            angular_neighbors=8,
            xc_reweight_mode="bounded",
        ),
        backbone=_AllLayerDummy(),
    )
    incompatible = reweighted.load_state_dict(
        position_only.state_dict(),
        strict=False,
    )
    assert all(
        name.startswith("measure_head.")
        for name in incompatible.missing_keys
    )
    with torch.no_grad():
        nn.init.normal_(
            reweighted.measure_head.linear.weight,
            std=0.2,
        )
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )
    base_coordinates, base_atomic_weights, _ = position_only(
        positions,
        template,
    )
    coordinates, atomic_weights, diagnostics = reweighted(
        positions,
        template,
    )
    torch.testing.assert_close(coordinates, base_coordinates)
    torch.testing.assert_close(atomic_weights, base_atomic_weights)
    raw = diagnostics["raw_atomic_measure_multiplier"]
    assert float((raw - 1.0).abs().max()) > 0.0
    assert float(raw.min()) >= 0.5
    assert float(raw.max()) <= 2.0


def test_grid_pooled_residual_is_function_preserving_controller_lift(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    torch.manual_seed(43)
    position_only = RadialAttentionGridController(
        template,
        replace(_config(), angular_neighbors=8),
        backbone=_AllLayerDummy(),
    )
    with torch.no_grad():
        nn.init.normal_(
            position_only.radius_head.linear.weight,
            std=2.0e-3,
        )
    residual = RadialAttentionGridController(
        template,
        replace(
            _config(),
            angular_neighbors=8,
            residual_energy_mode="grid_pooled",
            residual_radial_channels=4,
            residual_point_channels=4,
            residual_l_max=2,
            residual_hidden_channels=16,
        ),
        backbone=_AllLayerDummy(),
    )
    incompatible = residual.load_state_dict(
        position_only.state_dict(),
        strict=False,
    )
    assert incompatible.missing_keys
    assert all(
        name.startswith("residual_energy_head.")
        for name in incompatible.missing_keys
    )
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )
    base_coordinates, base_weights, _ = position_only(
        positions,
        template,
    )
    coordinates, weights, diagnostics = residual(
        positions,
        template,
    )
    torch.testing.assert_close(coordinates, base_coordinates)
    torch.testing.assert_close(weights, base_weights)
    torch.testing.assert_close(
        diagnostics["geometry_residual_energy"],
        torch.zeros_like(diagnostics["geometry_residual_energy"]),
    )
    with torch.no_grad():
        nn.init.normal_(
            residual.residual_energy_head.energy_head.weight,
            std=0.1,
        )
    moved_coordinates, moved_weights, moved_diagnostics = residual(
        positions,
        template,
    )
    torch.testing.assert_close(moved_coordinates, base_coordinates)
    torch.testing.assert_close(moved_weights, base_weights)
    assert float(
        moved_diagnostics["geometry_residual_energy"].abs()
    ) > 0.0


def test_grid_pooled_residual_is_rigid_motion_invariant(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    config = replace(
        _config(),
        residual_energy_mode="grid_pooled",
        residual_radial_channels=4,
        residual_point_channels=4,
        residual_l_max=2,
        residual_hidden_channels=16,
    )
    residual = GridPooledResidualEnergy(template, config)
    with torch.no_grad():
        nn.init.normal_(residual.energy_head.weight, std=0.1)
    batch = 2
    point_states = torch.randn(
        batch,
        len(template.atomic_numbers),
        template.maximum_directions,
        template.maximum_shells,
        config.hidden_channels,
    )
    valid = template.structured_valid_mask
    radii = template.parent_radii[
        template.atom_element_indices
    ][:, None, :].expand(
        -1,
        template.maximum_directions,
        -1,
    )[None].expand(batch, -1, -1, -1)
    weights = template.structured_parent_weights[
        None
    ].expand(batch, -1, -1, -1)
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )[None].expand(batch, -1, -1)
    reference, _ = residual(
        point_states,
        radii,
        weights,
        positions,
        valid,
    )
    translated, _ = residual(
        point_states,
        radii,
        weights,
        positions + positions.new_tensor([1.2, -0.7, 0.4]),
        valid,
    )
    rotation = positions.new_tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated, _ = residual(
        point_states,
        radii,
        weights,
        positions @ rotation.mT,
        valid,
    )
    torch.testing.assert_close(translated, reference)
    torch.testing.assert_close(rotated, reference)


def test_zero_attention_layers_provides_pointwise_ablation(
    hydrogen_grid,
) -> None:
    molecule, rule = hydrogen_grid
    template = ConsistentLebedevGridTemplate(molecule, rule)
    controller = RadialAttentionGridController(
        template,
        replace(_config(), attention_layers=0),
        backbone=_AllLayerDummy(),
    )
    positions = torch.as_tensor(
        molecule.atom_coords(),
        dtype=torch.float64,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    reference = positions[template.parent_atoms] + template.offsets
    torch.testing.assert_close(coordinates, reference, atol=2.0e-14, rtol=0.0)
    torch.testing.assert_close(
        weights,
        template.raw_weights,
        atol=2.0e-14,
        rtol=0.0,
    )
    for name, value in diagnostics.items():
        if name.startswith("attention_"):
            assert value.shape == (0, _config().attention_heads)


def test_point_encoder_is_direction_permutation_equivariant(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    positions = torch.as_tensor(
        hydrogen_grid[0].atom_coords(),
        dtype=torch.float64,
    )[None]
    baseline = controller.baseline.radii()
    by_atom = baseline[template.atom_element_indices]
    baseline_weight = (
        template.structured_parent_weights
        * controller.baseline.radial_jacobian()[
            template.atom_element_indices
        ][:, None, :]
    )
    layers = controller.backbone.all_layer_features_batch(
        positions,
        template.atomic_numbers,
    )
    expected = controller.point_encoder(
        layers,
        positions,
        by_atom,
        baseline_weight[None],
    )
    permutation = torch.arange(
        template.maximum_directions - 1,
        -1,
        -1,
    )
    permuted = copy.deepcopy(controller.point_encoder)
    permuted.directions.copy_(
        permuted.directions[:, permutation].clone()
    )
    permuted.valid_mask.copy_(
        permuted.valid_mask[:, permutation].clone()
    )
    actual = permuted(
        layers,
        positions,
        by_atom,
        baseline_weight[:, permutation][None],
    )
    torch.testing.assert_close(
        actual,
        expected[:, :, permutation],
        rtol=1.0e-6,
        atol=1.0e-7,
    )


def test_weight_transport_derivative_matches_finite_difference(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    baseline = controller.baseline.radii().detach()
    derivative = controller.baseline.node_derivatives().detach()
    by_atom = baseline[template.atom_element_indices]
    base_final = by_atom[None, :, None, :].expand(
        1,
        len(template.atomic_numbers),
        template.maximum_directions,
        template.maximum_shells,
    )
    perturbation = torch.zeros_like(base_final)
    perturbation[..., 3] = 0.01
    coefficients = torch.linspace(
        -0.3,
        0.4,
        template.points,
        dtype=torch.float64,
    )

    def objective(value: torch.Tensor) -> torch.Tensor:
        weights, _jacobian, _diagnostics = controller.weight_builder(
            baseline,
            derivative,
            base_final + value * perturbation,
        )
        return (
            template.pack_structured(weights)[0] * coefficients
        ).sum()

    coordinate = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    analytic = torch.autograd.grad(objective(coordinate), coordinate)[0]
    step = 1.0e-5
    finite = (
        objective(torch.tensor(step, dtype=torch.float64))
        - objective(torch.tensor(-step, dtype=torch.float64))
    ) / (2.0 * step)
    torch.testing.assert_close(
        analytic,
        finite,
        rtol=2.0e-5,
        atol=2.0e-8,
    )


def test_nonzero_radius_head_reaches_every_all_layer_feature(
    hydrogen_grid,
) -> None:
    template, controller = _controller(hydrogen_grid)
    with torch.no_grad():
        nn.init.normal_(
            controller.radius_head.linear.weight,
            std=1.0e-2,
        )
    positions = torch.as_tensor(
        hydrogen_grid[0].atom_coords(),
        dtype=torch.float64,
    )
    coordinates, weights, _diagnostics = controller(
        positions,
        template,
    )
    loss = coordinates.square().mean() + 1.0e-3 * weights.square().mean()
    loss.backward()
    for parameter in controller.backbone.layer_scales:
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad))
        assert float(parameter.grad.abs()) > 0.0


def test_monotone_node_derivative_is_identity_and_positive() -> None:
    source = torch.tensor(
        [0.1, 0.3, 0.8, 1.7],
        dtype=torch.float64,
    )
    identity = monotone_node_derivatives(source, source)
    torch.testing.assert_close(identity, torch.ones_like(identity))
    target = torch.tensor(
        [0.12, 0.35, 0.9, 2.0],
        dtype=torch.float64,
    )
    derivative = monotone_node_derivatives(source, target)
    assert bool((derivative > 0.0).all())
