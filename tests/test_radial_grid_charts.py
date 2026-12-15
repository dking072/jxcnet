from __future__ import annotations

import copy

import pytest
import torch
from e3nn import o3
from torch import nn

from model.pbe_operator.classical_grid_rules import (
    classical_rule_ladder,
)
from model.pbe_operator.radial_attention_grid import (
    ConsistentLebedevGridTemplate,
)
from model.pbe_operator.hub_spoke_grid import PositiveSpokeRadialMap
from model.pbe_operator.hub_spoke_grid import (
    _wrap_positions_in_periodic_cell,
    _atom_to_point_irrep_gather,
    AtomwiseEquivariantTwoVectorFrame,
    AtomwiseFeatureL1L2Frame,
    AtomwiseL1ResidualRotation,
    AtomwiseGlobalSG1Frame,
    AtomwiseGlobalSG1TwoVectorFrame,
    AtomwiseCanonicalTwoVectorFrame,
    AtomwiseCanonicalSeededTwoVectorFrame,
    AtomwiseCanonicalQuaternionFrame,
    AtomwiseCanonicalL2Frame,
    LearnedGlobalMomentFrame,
    AtomwiseLegacyTwoVectorFrame,
    AtomwiseReferenceFreeFrame,
    AtomwiseReferenceFreeLieFrame,
    AtomwiseLearnedL2SaltFrame,
    AtomwiseSaltedTwoVectorFrame,
    AtomwiseSG1L2Frame,
    AtomwiseTwoVectorFrame,
    DirectCDFSpokeHead,
    EquiformerV3HubAdapter,
    HubSpokeGridConfig,
    HubSpokeGridController,
    QuantileSpokeRadialMap,
    StickBreakingSpokeRadialMap,
    rotation_vector_to_matrix,
    proper_octahedral_rotations,
    l2_spherical_to_cartesian_tensor,
    expand_symmetry_averaged_template,
    lebedev_octahedral_permutations,
    transfer_hub_spoke_state_dict,
)
from model.pbe_operator.radial_grid_charts import (
    MonotoneRQSCDF,
    RadialImportanceQuantileChart,
    RadialImportanceQuantileHead,
    StickBreakingRadialChart,
    StickBreakingRadialHead,
)
from model.pbe_operator.transport_quadrature import (
    assemble_transport_grid,
)


torch.set_default_dtype(torch.float64)


def test_periodic_position_wrapping_is_lattice_image_invariant() -> None:
    cell = torch.tensor(
        (
            (8.0, 0.0, 0.0),
            (1.25, 7.5, 0.0),
            (-0.4, 0.75, 9.0),
        )
    )
    positions = torch.tensor(
        (((-0.2, 2.0, 8.9), (8.4, -0.1, 0.3), (4.0, 3.0, 2.0)),),
        requires_grad=True,
    )
    images = torch.tensor(((2.0, -1.0, 3.0), (-2.0, 4.0, -1.0), (0.0, 0.0, 0.0)))
    translated = positions + torch.einsum("ai,ij->aj", images, cell).unsqueeze(0)

    wrapped = _wrap_positions_in_periodic_cell(positions, cell)
    translated_wrapped = _wrap_positions_in_periodic_cell(translated, cell)
    torch.testing.assert_close(translated_wrapped, wrapped, atol=2.0e-14, rtol=0.0)

    tangent = torch.randn_like(positions)
    _, wrapped_tangent = torch.func.jvp(
        lambda value: _wrap_positions_in_periodic_cell(value, cell),
        (positions,),
        (tangent,),
    )
    _, translated_tangent = torch.func.jvp(
        lambda value: _wrap_positions_in_periodic_cell(value, cell),
        (translated,),
        (tangent,),
    )
    torch.testing.assert_close(translated_tangent, wrapped_tangent)
    torch.testing.assert_close(wrapped_tangent, tangent)


def test_segmented_irrep_transpose_matches_native_indexing(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(733)
    values = torch.randn(2, 7, 5, 9, generator=generator, requires_grad=True)
    point_atoms = torch.randint(7, (113,), generator=generator)
    tangent = torch.randn_like(values)
    value_bar = torch.randn(2, 113, 5, 9, generator=generator)
    tangent_bar = torch.randn(2, 113, 5, 9, generator=generator)

    def evaluate(local_values):
        return _atom_to_point_irrep_gather(local_values, point_atoms)

    monkeypatch.setenv("NAO_SEGMENTED_IRREP_TRANSPOSE", "0")
    reference, reference_tangent = torch.func.jvp(evaluate, (values,), (tangent,))
    (reference_gradient,) = torch.autograd.grad(
        (reference * value_bar + reference_tangent * tangent_bar).sum(),
        values,
    )
    candidate_values = values.detach().clone().requires_grad_(True)
    monkeypatch.setenv("NAO_SEGMENTED_IRREP_TRANSPOSE", "1")
    candidate, candidate_tangent = torch.func.jvp(evaluate, (candidate_values,), (tangent,))
    (candidate_gradient,) = torch.autograd.grad(
        (candidate * value_bar + candidate_tangent * tangent_bar).sum(),
        candidate_values,
    )
    torch.testing.assert_close(candidate, reference)
    torch.testing.assert_close(candidate_tangent, reference_tangent)
    torch.testing.assert_close(candidate_gradient, reference_gradient)


class _StickTestHub(nn.Module):
    """Small covariant hub used to exercise rotation plus stick batching."""

    feature_widths = (4, 3)
    l_max = 1
    feature_irreps = o3.Irreps("4x0e + 3x1o")

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        first = positions_bohr.roll(-1, dims=0) - positions_bohr
        second = positions_bohr.roll(-2, dims=0) - positions_bohr
        third = positions_bohr.roll(1, dims=0) - positions_bohr
        distance = torch.linalg.vector_norm(first, dim=-1)
        scalar = torch.stack(
            (
                torch.ones_like(distance),
                distance,
                atomic_numbers.to(distance) / 8.0,
                distance.square(),
            ),
            dim=-1,
        )[..., None]
        vectors = torch.stack((first, second, third), dim=1)
        return [
            scalar.to(torch.float32) * self.scale,
            vectors.to(torch.float32) * self.scale,
        ]


class _ReferenceFrameTestHub(nn.Module):
    feature_widths = (4, 3, 2)
    l_max = 2
    feature_irreps = o3.Irreps("4x0e + 3x1o + 2x2e")

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        vector = positions_bohr.roll(-1, dims=0) - positions_bohr
        distance = torch.linalg.vector_norm(vector, dim=-1)
        direction = vector / distance[:, None].clamp_min(1.0e-12)
        y1 = o3.spherical_harmonics(1, direction, normalize=True, normalization="component")
        y2 = o3.spherical_harmonics(2, direction, normalize=True, normalization="component")
        scalar = torch.stack(
            (
                torch.ones_like(distance),
                distance,
                atomic_numbers.to(distance) / 8.0,
                distance.square(),
            ),
            dim=-1,
        )[..., None]
        return [
            scalar.float(),
            torch.stack((y1, distance[:, None] * y1, y1.square()), dim=1).float(),
            torch.stack((y2, distance[:, None] * y2), dim=1).float(),
        ]


def test_equiformer_adapter_loads_published_checkpoint_state(tmp_path) -> None:
    checkpoint = tmp_path / "published.pt"
    torch.save(
        {"state_dict": {"module.scale": torch.tensor(2.5)}},
        checkpoint,
    )
    model = _StickTestHub()
    adapter = EquiformerV3HubAdapter(model=model, checkpoint=checkpoint)
    torch.testing.assert_close(
        model.scale,
        torch.tensor(2.5, dtype=model.scale.dtype),
    )
    assert adapter.pretrained_checkpoint == str(checkpoint.resolve())


@pytest.fixture(scope="module")
def ethanol_element_template() -> ConsistentLebedevGridTemplate:
    from pyscf import gto

    molecule = gto.M(
        atom=("C 0 0 0; O 0 0 1.35; H 0.95 0 -0.35; H -0.95 0 -0.35"),
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    rule = {value.name: value for value in classical_rule_ladder()}["r7-screen-heavy20-h8-a50"]
    return ConsistentLebedevGridTemplate(molecule, rule)


@pytest.fixture(scope="module")
def heterogeneous_angular_template() -> ConsistentLebedevGridTemplate:
    """C/O retain Lebedev-50 while H uses a padded Lebedev-38 chart."""

    from pyscf import gto

    molecule = gto.M(
        atom=("C 0 0 0; O 0 0 1.35; H 0.95 0 -0.35; H -0.95 0 -0.35"),
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    rule = {value.name: value for value in classical_rule_ladder()}[
        "r7-frontier-heavy14a50-h5a38"
    ]
    return ConsistentLebedevGridTemplate(molecule, rule)


def test_direct_cdf_resolution_transfer_copies_only_learned_state() -> None:
    """A direct-CDF chart is continuous and has no radial-slot embedding."""

    from pyscf import gto

    molecule = gto.M(
        atom=("C 0 0 0; O 0 0 1.35; H 0.95 0 -0.35; H -0.95 0 -0.35"),
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    rules = {value.name: value for value in classical_rule_ladder()}
    source_template = ConsistentLebedevGridTemplate(
        molecule, rules["r7-frontier-heavy12-h5-a50"]
    )
    target_template = ConsistentLebedevGridTemplate(
        molecule, rules["r7-screen-heavy16-h8-a50"]
    )
    config = HubSpokeGridConfig(
        backbone="injected",
        radial_mode="residual",
        radial_chart="quantile",
        quantile_bins=8,
        quantile_direct_parameters=True,
        l_max=1,
        feature_widths=(4, 3),
        weight_hidden_channels=12,
        slot_embedding_channels=5,
        elements=(1, 6, 8),
        enable_isotropic_residual=True,
    )
    source = HubSpokeGridController(
        source_template, config, backbone=_StickTestHub()
    )
    target = HubSpokeGridController(
        target_template, config, backbone=_StickTestHub()
    )
    with torch.no_grad():
        for index, parameter in enumerate(source.parameters()):
            parameter.fill_(0.01 * (index + 1))

    source_topology = source.radial_map.evaluation_points.detach().clone()
    target_topology = target.radial_map.evaluation_points.detach().clone()
    report = transfer_hub_spoke_state_dict(source.state_dict(), target)

    assert report.interpolated_parameters == ()
    assert report.source_slot_counts == report.target_slot_counts == ()
    assert len(report.exactly_copied_parameters) == len(dict(target.named_parameters()))
    for (source_name, source_parameter), (target_name, target_parameter) in zip(
        source.named_parameters(), target.named_parameters(), strict=True
    ):
        assert source_name == target_name
        torch.testing.assert_close(target_parameter, source_parameter)
    # Resolution-dependent topology remains owned by the target template.
    torch.testing.assert_close(source.radial_map.evaluation_points, source_topology)
    torch.testing.assert_close(target.radial_map.evaluation_points, target_topology)
    assert len(target_topology) > len(source_topology)


def test_heterogeneous_angular_template_and_direct_cdf_are_exact(
    heterogeneous_angular_template: ConsistentLebedevGridTemplate,
) -> None:
    template = heterogeneous_angular_template
    counts = {
        int(element): int(count)
        for element, count in zip(
            template.elements,
            template.element_direction_counts,
            strict=True,
        )
    }
    assert counts == {1: 38, 6: 50, 8: 50}
    assert template.point_index.shape == (4, 50, 14)
    assert int(template.structured_valid_mask.sum()) == template.points

    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="l1-lie",
        ),
        backbone=_StickTestHub(),
    ).double()
    assert len(controller.radial_map.scale_evaluation_points) == 2 * 38 + 2 * 50
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, _ = controller(positions, template)
    torch.testing.assert_close(
        coordinates - positions[template.parent_atoms],
        template.offsets,
        rtol=5.0e-12,
        atol=5.0e-12,
    )
    torch.testing.assert_close(
        weights,
        template.raw_weights,
        rtol=5.0e-12,
        atol=5.0e-12,
    )
    shifted = positions.detach().clone()
    shifted[1, 0] += 0.04
    batch_positions = torch.stack((positions.detach(), shifted))
    batch_coordinates, batch_weights, _ = controller.forward_batch(
        batch_positions, template
    )
    for index, geometry in enumerate(batch_positions):
        serial_coordinates, serial_weights, _ = controller(geometry, template)
        torch.testing.assert_close(
            batch_coordinates[index], serial_coordinates, rtol=2e-11, atol=2e-11
        )
        torch.testing.assert_close(
            batch_weights[index], serial_weights, rtol=2e-11, atol=2e-11
        )
    energy = (
        weights
        * (
            coordinates.square().sum(dim=-1)
            + 0.03 * torch.sin(coordinates).sum(dim=-1)
        )
    ).sum()
    gradient = torch.autograd.grad(energy, positions)[0]
    assert bool(torch.isfinite(gradient).all())


@pytest.mark.parametrize(
    ("rule_name", "hydrogen_shells", "heavy_shells"),
    (
        ("r7-frontier-heavy40-h16-a50", 16, 40),
        ("r7-frontier-heavy50-h20-a50", 20, 50),
    ),
)
def test_high_rank_templates_preserve_innermost_radial_shells(
    rule_name: str,
    hydrogen_shells: int,
    heavy_shells: int,
) -> None:
    from pyscf import gto

    molecule = gto.M(
        atom=("C 0 0 0; O 0 0 1.35; H 0.95 0 -0.35; H -0.95 0 -0.35"),
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    rule = {value.name: value for value in classical_rule_ladder()}[rule_name]
    template = ConsistentLebedevGridTemplate(molecule, rule)
    counts = {
        int(element): int(count)
        for element, count in zip(
            template.elements,
            template.element_shell_counts,
            strict=True,
        )
    }
    assert counts == {1: hydrogen_shells, 6: heavy_shells, 8: heavy_shells}
    assert set(int(value) for value in template.element_direction_counts) == {50}


def _stick_inputs(
    chart: StickBreakingRadialChart,
    batch: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(731)
    first = 0.2 * torch.randn(
        batch,
        chart.atoms,
        chart.directions,
        generator=generator,
    )
    extent = 0.2 * torch.randn(
        batch,
        chart.atoms,
        chart.directions,
        generator=generator,
    )
    fractions = 0.4 * torch.randn(
        batch,
        chart.atoms,
        chart.directions,
        chart.shells - 1,
        generator=generator,
    )
    return first, extent, fractions


def test_stick_zero_output_exactly_reproduces_parent(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    chart = StickBreakingRadialChart(template)
    first = torch.zeros(1, chart.atoms, chart.directions)
    extent = torch.zeros_like(first)
    logits = torch.zeros(*first.shape, chart.shells - 1)
    radii, weights, diagnostics = chart(first, extent, logits)
    torch.testing.assert_close(
        radii,
        chart.reference_radii[None],
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    torch.testing.assert_close(
        weights,
        template.structured_parent_weights[None],
        rtol=3.0e-14,
        atol=3.0e-14,
    )
    active = chart.valid_mask[None]
    torch.testing.assert_close(
        diagnostics["radial_jacobian"][active],
        torch.ones_like(diagnostics["radial_jacobian"][active]),
        rtol=3.0e-14,
        atol=3.0e-14,
    )


def test_stick_exact_triangle_conversion_reproduces_radii_and_weights(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    chart = StickBreakingRadialChart(ethanol_element_template)
    generator = torch.Generator().manual_seed(111)
    log_interval = 0.35 * torch.randn(
        2,
        chart.atoms,
        chart.directions,
        chart.shells,
        generator=generator,
    )
    valid = chart.valid_mask[None].expand_as(log_interval)
    increments = chart.reference_increments[None] * torch.exp(log_interval)
    increments = torch.where(valid, increments, torch.zeros_like(increments))
    triangle_radii = torch.where(
        valid,
        torch.cumsum(increments, dim=-1),
        torch.zeros_like(increments),
    )
    targets = chart.targets_from_triangle(triangle_radii)
    radii, weights, _ = chart(
        targets.first_log_residual,
        targets.extent_log_residual,
        targets.fraction_logits,
    )
    radius_ratio = torch.zeros_like(radii)
    radius_ratio[valid] = (
        triangle_radii[valid] / chart.reference_radii[None].expand_as(radii)[valid]
    )
    derivative_ratio = torch.zeros_like(increments)
    derivative_ratio[valid] = (
        increments[valid] / chart.reference_increments[None].expand_as(increments)[valid]
    )
    expected_weight = (
        chart.reference_atomic_weights[None] * radius_ratio.square() * derivative_ratio
    )
    assert float((radii - triangle_radii).abs().max()) < 1.0e-12
    assert float((weights - expected_weight).abs().max()) < 1.0e-10


def test_stick_conversion_matches_production_triangle_map(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    """Exercise the exact conversion against PositiveSpokeRadialMap itself."""

    template = ethanol_element_template
    triangle = PositiveSpokeRadialMap(
        template,
        mode="residual",
        residual_log_scale=0.37,
        elements=(1, 6, 8),
        base_trainable=False,
    )
    # A real hub head is a function of the atom, direction, and increment
    # slot.  Repeated prefix rows therefore agree.  Construct that tied field
    # explicitly instead of assigning unrelated random values to duplicate
    # evaluations.
    evaluation_direction = template.point_directions[triangle.evaluation_points]
    field = 0.35 * torch.sin(
        0.37 * triangle.evaluation_blocks.to(torch.float64)
        + 0.8 * evaluation_direction[:, 0]
        - 0.4 * evaluation_direction[:, 1]
    )
    flat_radii, flat_weights, _ = triangle(field, template)
    triangle_radii = template.unpack_physical(flat_radii[None])
    chart = StickBreakingRadialChart(template)
    targets = chart.targets_from_triangle(triangle_radii)
    stick_radii, stick_weights, _ = chart(
        targets.first_log_residual,
        targets.extent_log_residual,
        targets.fraction_logits,
    )
    reconstructed_radii = template.pack_structured(stick_radii).squeeze(0)
    reconstructed_weights = template.pack_structured(stick_weights).squeeze(0)
    torch.testing.assert_close(reconstructed_radii, flat_radii, rtol=2.0e-13, atol=2.0e-13)
    torch.testing.assert_close(reconstructed_weights, flat_weights, rtol=5.0e-13, atol=2.0e-12)

    # Equality of the native atomic rule must survive the complete molecular
    # assembly, including recomputation of the Becke partition at the moved
    # nodes.  This is the deployed quadrature object consumed by the XC functional.
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.55],
            [1.80, 0.0, -0.66],
            [-1.80, 0.0, -0.66],
        ]
    )
    triangle_coordinates = (
        positions[template.parent_atoms] + flat_radii[:, None] * template.point_directions
    )
    stick_coordinates = (
        positions[template.parent_atoms] + reconstructed_radii[:, None] * template.point_directions
    )
    triangle_grid = assemble_transport_grid(
        template,
        positions,
        triangle_coordinates,
        atomic_weights=flat_weights,
        measure_mode="complete",
    )
    stick_grid = assemble_transport_grid(
        template,
        positions,
        stick_coordinates,
        atomic_weights=reconstructed_weights,
        measure_mode="complete",
    )
    torch.testing.assert_close(
        stick_grid.partition,
        triangle_grid.partition,
        rtol=2.0e-13,
        atol=2.0e-13,
    )
    torch.testing.assert_close(
        stick_grid.grid_weights,
        triangle_grid.grid_weights,
        rtol=8.0e-13,
        atol=2.0e-12,
    )


def test_stick_hub_controller_rotation_and_vectorized_batch(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="stick",
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
        ),
        backbone=_StickTestHub(),
    ).double()
    assert isinstance(controller.radial_map, StickBreakingSpokeRadialMap)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    parent_coordinates = positions[template.parent_atoms] + template.offsets
    torch.testing.assert_close(
        coordinates,
        parent_coordinates,
        rtol=0.0,
        atol=2.0e-13,
    )
    torch.testing.assert_close(
        diagnostics["frame_rotation_angle"],
        torch.zeros_like(diagnostics["frame_rotation_angle"]),
        rtol=0.0,
        atol=0.0,
    )
    # Identity values alone are insufficient for conservative-force
    # initialization.  The residual grid coordinate/weight VJP must also
    # vanish with respect to geometry.
    coordinate_probe = torch.linspace(
        -0.7,
        0.9,
        coordinates.numel(),
        dtype=coordinates.dtype,
    ).reshape_as(coordinates)
    weight_probe = torch.linspace(
        0.3,
        1.1,
        weights.numel(),
        dtype=weights.dtype,
    )
    residual_scalar = ((coordinates - parent_coordinates) * coordinate_probe).sum() + (
        (weights - template.raw_weights) * weight_probe
    ).sum()
    residual_gradient = torch.autograd.grad(
        residual_scalar,
        positions,
        retain_graph=True,
    )[0]
    torch.testing.assert_close(
        residual_gradient,
        torch.zeros_like(residual_gradient),
        rtol=0.0,
        atol=0.0,
    )
    radii = torch.linalg.vector_norm(coordinates - positions[template.parent_atoms], dim=-1)
    parent_radii = torch.linalg.vector_norm(template.offsets, dim=-1)
    torch.testing.assert_close(radii, parent_radii, rtol=3e-12, atol=3e-12)
    torch.testing.assert_close(weights, template.raw_weights, rtol=3e-12, atol=3e-12)
    assert float(diagnostics["frame_determinant"].min()) > 1.0 - 1.0e-10

    shifted = positions.detach().clone()
    shifted[1, 0] += 0.04
    batched_positions = torch.stack((positions.detach(), shifted))
    batch_coordinates, batch_weights, _ = controller.forward_batch(batched_positions, template)
    for index, geometry in enumerate(batched_positions):
        serial_coordinates, serial_weights, _ = controller(geometry, template)
        torch.testing.assert_close(
            batch_coordinates[index],
            serial_coordinates,
            rtol=2e-11,
            atol=2e-11,
        )
        torch.testing.assert_close(
            batch_weights[index],
            serial_weights,
            rtol=2e-12,
            atol=2e-12,
        )

    energy = (
        weights * (coordinates.square().sum(dim=-1) + 0.07 * torch.sin(coordinates).sum(dim=-1))
    ).sum()
    gradient = torch.autograd.grad(energy, positions, create_graph=True)[0]
    assert bool(torch.isfinite(gradient).all())


def test_quantile_hub_controller_rotation_and_vectorized_batch(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_scale=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
        ),
        backbone=_StickTestHub(),
    ).double()
    assert isinstance(controller.radial_map, QuantileSpokeRadialMap)
    assert controller.quantile_scale_head is not None
    assert controller.quantile_height_head is None
    assert controller.quantile_derivative_head is not None
    trainable = controller.set_grid_head_only_trainable()
    assert trainable
    assert not any(name.startswith("backbone.") for name in trainable)
    assert not controller.backbone.scale.requires_grad
    assert any(name.startswith("head.") for name in trainable)
    assert any(name.startswith("quantile_scale_head.") for name in trainable)
    assert any(name.startswith("quantile_derivative_head.") for name in trainable)
    assert any(name.startswith("frame_head.") for name in trainable)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    radii = torch.linalg.vector_norm(coordinates - positions[template.parent_atoms], dim=-1)
    parent_radii = torch.linalg.vector_norm(template.offsets, dim=-1)
    torch.testing.assert_close(radii, parent_radii, rtol=4e-12, atol=4e-12)
    torch.testing.assert_close(weights, template.raw_weights, rtol=5e-12, atol=5e-12)
    assert bool((diagnostics["quantile_cdf_derivative"] > 0.0).all())

    shifted = positions.detach().clone()
    shifted[1, 0] += 0.04
    batched_positions = torch.stack((positions.detach(), shifted))
    batch_coordinates, batch_weights, _ = controller.forward_batch(batched_positions, template)
    for index, geometry in enumerate(batched_positions):
        serial_coordinates, serial_weights, _ = controller(geometry, template)
        torch.testing.assert_close(
            batch_coordinates[index], serial_coordinates, rtol=2e-11, atol=2e-11
        )
        torch.testing.assert_close(batch_weights[index], serial_weights, rtol=2e-11, atol=2e-11)

    energy = (
        weights * (coordinates.square().sum(dim=-1) + 0.07 * torch.sin(coordinates).sum(dim=-1))
    ).sum()
    named_parameters = [
        (name, parameter)
        for name, parameter in controller.named_parameters()
        if parameter.requires_grad
    ]
    parameters = [parameter for _name, parameter in named_parameters]
    gradients = torch.autograd.grad(energy, [positions, *parameters], allow_unused=True)
    assert bool(torch.isfinite(gradients[0]).all())
    assert any(
        gradient is not None and float(gradient.abs().max()) > 0.0 for gradient in gradients[1:]
    )
    assert any(
        name.startswith("quantile_scale_head.")
        and gradient is not None
        and float(gradient.abs().max()) > 0.0
        for (name, _parameter), gradient in zip(
            named_parameters,
            gradients[1:],
            strict=True,
        )
    )


def test_direct_cdf_l1_lie_controller_has_identity_first_jet(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="l1-lie",
        ),
        backbone=_StickTestHub(),
    ).double()
    assert controller.head is None
    assert isinstance(controller.direct_quantile_head, DirectCDFSpokeHead)
    assert isinstance(controller.frame_head, AtomwiseL1ResidualRotation)
    assert not any(
        "slot_embedding" in name or "block_xi" in name
        for name, _value in controller.named_parameters()
    )
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    torch.testing.assert_close(
        coordinates - positions[template.parent_atoms],
        template.offsets,
        rtol=5.0e-12,
        atol=5.0e-12,
    )
    torch.testing.assert_close(weights, template.raw_weights, rtol=5.0e-12, atol=5.0e-12)
    assert float(diagnostics["maximum_rotation"]) == 0.0

    tangent = torch.randn_like(positions)

    def residual_grid(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        point, measure, _ = controller(value, template)
        return point - value[template.parent_atoms], measure

    (_value, derivative) = torch.func.jvp(residual_grid, (positions,), (tangent,))
    torch.testing.assert_close(
        derivative[0], torch.zeros_like(derivative[0]), atol=2.0e-10, rtol=0.0
    )
    torch.testing.assert_close(
        derivative[1], torch.zeros_like(derivative[1]), atol=2.0e-10, rtol=0.0
    )

    shifted = positions.detach().clone()
    shifted[1, 0] += 0.04
    batch_positions = torch.stack((positions.detach(), shifted))
    batch_coordinates, batch_weights, _ = controller.forward_batch(batch_positions, template)
    for index, geometry in enumerate(batch_positions):
        serial_coordinates, serial_weights, _ = controller(geometry, template)
        torch.testing.assert_close(
            batch_coordinates[index], serial_coordinates, rtol=2e-11, atol=2e-11
        )
        torch.testing.assert_close(batch_weights[index], serial_weights, rtol=2e-11, atol=2e-11)

    # A zero first jet is not sufficient: the force-loss update traverses a
    # mixed geometry/parameter derivative.  Qualify that cold-start jet too,
    # since a norm-based Rodrigues formula can be first-order finite while its
    # reverse-over-forward rule is undefined at the zero rotation vector.
    coordinates, weights, _ = controller(positions, template)
    energy = (
        weights * (coordinates.square().sum(dim=-1) + 0.03 * torch.sin(coordinates).sum(dim=-1))
    ).sum()
    force = -torch.autograd.grad(energy, positions, create_graph=True)[0]
    force_loss = force.square().mean()
    gradients = torch.autograd.grad(
        force_loss,
        tuple(controller.parameters()),
        allow_unused=True,
    )
    assert all(gradient is None or bool(torch.isfinite(gradient).all()) for gradient in gradients)


def test_direct_cdf_salted_two_vector_controller_has_parent_value_and_first_jet(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    """Qualify the complete cold controller, not only the small frame unit."""

    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="salted-two-vector",
            frame_output_scale=1.0,
            frame_gs_degeneracy_tau=0.3,
            frame_gs_salt_scale=1.0,
        ),
        backbone=_StickTestHub(),
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    torch.testing.assert_close(
        coordinates - positions[template.parent_atoms],
        template.offsets,
        rtol=5.0e-12,
        atol=5.0e-12,
    )
    torch.testing.assert_close(weights, template.raw_weights, rtol=5.0e-12, atol=5.0e-12)
    torch.testing.assert_close(
        diagnostics["frame_laboratory_salt_gate"],
        torch.ones_like(diagnostics["frame_laboratory_salt_gate"]),
        atol=0.0,
        rtol=0.0,
    )

    tangent = torch.randn_like(positions)

    def residual_grid(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        point, measure, _ = controller(value, template)
        return point - value[template.parent_atoms], measure

    (_value, derivative) = torch.func.jvp(residual_grid, (positions,), (tangent,))
    torch.testing.assert_close(
        derivative[0], torch.zeros_like(derivative[0]), atol=2.0e-10, rtol=0.0
    )
    torch.testing.assert_close(
        derivative[1], torch.zeros_like(derivative[1]), atol=2.0e-10, rtol=0.0
    )

    energy = (
        weights * (coordinates.square().sum(dim=-1) + 0.03 * torch.sin(coordinates).sum(dim=-1))
    ).sum()
    force = -torch.autograd.grad(energy, positions, create_graph=True)[0]
    gradients = torch.autograd.grad(
        force.square().mean(),
        tuple(controller.parameters()),
        allow_unused=True,
    )
    assert all(gradient is None or bool(torch.isfinite(gradient).all()) for gradient in gradients)
    named_gradients = dict(zip((name for name, _ in controller.named_parameters()), gradients))
    assert float(named_gradients["frame_head.first_projection"].norm()) > 0.0
    assert float(named_gradients["frame_head.second_projection"].norm()) > 0.0


def test_direct_cdf_head_supports_sixteen_bins() -> None:
    template = type(
        "Template",
        (),
        {"atomic_numbers": torch.tensor([6, 1, 8])},
    )()
    head = DirectCDFSpokeHead(
        template,
        feature_widths=(4, 3),
        l_max=1,
        element_embedding_channels=5,
        hidden_channels=7,
        elements=(1, 6, 8),
        bins=16,
        normalize_equivariant_features=True,
        field_scale=0.1,
    ).double()
    assert head.parameter_count == 34

    features = [
        torch.randn(2, 3, 4, 1),
        torch.randn(2, 3, 3, 3),
    ]
    directions = torch.randn(2, 11, 3)
    directions = directions / torch.linalg.vector_norm(
        directions, dim=-1, keepdim=True
    )
    output, _ = head.forward_batch(
        features,
        directions,
        torch.randint(3, (11,)),
    )
    assert output.shape == (2, 11, 34)
    assert bool(torch.isfinite(output).all())


def test_packed_irrep_spoke_gather_matches_separate_mixed_reverse(
    monkeypatch,
) -> None:
    template = type(
        "Template",
        (),
        {"atomic_numbers": torch.tensor([6, 1, 8])},
    )()
    head = DirectCDFSpokeHead(
        template,
        feature_widths=(4, 3, 3, 2),
        l_max=3,
        element_embedding_channels=5,
        hidden_channels=7,
        elements=(1, 6, 8),
        bins=4,
        normalize_equivariant_features=True,
        field_scale=0.1,
    ).double()
    generator = torch.Generator().manual_seed(884)
    with torch.no_grad():
        for module in head.modules():
            if isinstance(module, nn.Linear):
                module.weight.normal_(generator=generator)
                module.bias.normal_(generator=generator)
    features = tuple(
        torch.randn(
            2,
            3,
            width,
            2 * degree + 1,
            generator=generator,
            requires_grad=True,
        )
        for degree, width in enumerate(head.feature_widths)
    )
    directions = torch.randn(2, 11, 3, generator=generator, requires_grad=True)
    spoke_atoms = torch.randint(3, (11,), generator=generator)
    feature_tangents = tuple(torch.randn_like(value) for value in features)
    direction_tangent = torch.randn_like(directions)

    def evaluate(*inputs):
        local_features = list(inputs[:-1])
        return head._forward_batch(local_features, inputs[-1], spoke_atoms)[0]

    inputs = (*features, directions)
    tangents = (*feature_tangents, direction_tangent)
    monkeypatch.setenv("NAO_PACKED_IRREP_SPOKE_GATHER", "0")
    reference, reference_tangent = torch.func.jvp(evaluate, inputs, tangents)
    monkeypatch.setenv("NAO_PACKED_IRREP_SPOKE_GATHER", "1")
    candidate, candidate_tangent = torch.func.jvp(evaluate, inputs, tangents)
    torch.testing.assert_close(candidate, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(candidate_tangent, reference_tangent, atol=2e-11, rtol=2e-11)

    primal_bar = torch.randn_like(candidate)
    tangent_bar = torch.randn_like(candidate_tangent)

    def mixed_scalar(enabled: str):
        monkeypatch.setenv("NAO_PACKED_IRREP_SPOKE_GATHER", enabled)
        primal, tangent = torch.func.jvp(evaluate, inputs, tangents)
        return (primal * primal_bar).sum() + (tangent * tangent_bar).sum()

    differentiable = (*features, directions, *tuple(head.parameters()))
    reference_bars = torch.autograd.grad(mixed_scalar("0"), differentiable, retain_graph=True)
    candidate_bars = torch.autograd.grad(mixed_scalar("1"), differentiable)
    for candidate_bar, reference_bar in zip(candidate_bars, reference_bars, strict=True):
        torch.testing.assert_close(candidate_bar, reference_bar, atol=3e-10, rtol=3e-10)


def test_lie_rotation_is_bounded_and_regular() -> None:
    rotation = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0e-10, -2.0e-10, 3.0e-10], [0.2, -0.1, 0.3]],
        requires_grad=True,
    )
    matrix = rotation_vector_to_matrix(rotation)
    identity = torch.eye(3).expand_as(matrix)
    torch.testing.assert_close(matrix.mT @ matrix, identity, rtol=2.0e-12, atol=2.0e-12)
    torch.testing.assert_close(torch.linalg.det(matrix), torch.ones(3), rtol=2.0e-12, atol=2.0e-12)
    gradient = torch.autograd.grad(matrix.square().sum(), rotation, retain_graph=True)[0]
    assert bool(torch.isfinite(gradient).all())
    probe = torch.arange(27, dtype=matrix.dtype).reshape_as(matrix) / 27.0
    first = torch.autograd.grad((matrix * probe).sum(), rotation, create_graph=True)[0]
    mixed = torch.autograd.grad((first * torch.tensor([0.3, -0.4, 0.2])).sum(), rotation)[0]
    assert bool(torch.isfinite(first).all())
    assert bool(torch.isfinite(mixed).all())


def test_l1_lie_rotation_uses_vector_magnitude_as_confidence() -> None:
    head = AtomwiseL1ResidualRotation(
        4,
        3,
        maximum_angle_degrees=20.0,
        output_scale=1.0,
    )
    with torch.no_grad():
        head.coefficients.bias.fill_(1.0)
    scalar = torch.zeros(2, 4, 1, dtype=torch.float32)
    vector = torch.zeros(2, 3, 3, dtype=torch.float32)
    vector[1, :, 0] = 1.0e-4
    _frame, diagnostics = head(scalar, vector)
    angle = diagnostics["frame_rotation_angle"]
    assert float(angle[0]) == 0.0
    assert float(angle[1]) > 0.0
    assert "frame_symmetry_discriminant" not in diagnostics

    _frame, doubled = head(scalar, 2.0 * vector)
    torch.testing.assert_close(
        doubled["frame_rotation_angle"][1],
        2.0 * angle[1],
        rtol=2.0e-6,
        atol=0.0,
    )


def test_l2_cartesian_conversion_is_equivariant() -> None:
    generator = torch.Generator().manual_seed(20260804)
    directions = torch.randn(17, 3, generator=generator)
    directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
    harmonics = o3.spherical_harmonics(2, directions, normalize=True, normalization="component")
    tensor = l2_spherical_to_cartesian_tensor(harmonics)
    identity = torch.eye(3, dtype=directions.dtype)
    torch.testing.assert_close(
        tensor,
        directions[..., :, None] * directions[..., None, :] - identity / 3.0,
        atol=3.0e-12,
        rtol=3.0e-12,
    )

    rotation = o3.rand_matrix(dtype=directions.dtype)
    rotated_directions = directions @ rotation.mT
    rotated_harmonics = o3.spherical_harmonics(
        2,
        rotated_directions,
        normalize=True,
        normalization="component",
    )
    rotated_tensor = l2_spherical_to_cartesian_tensor(rotated_harmonics)
    torch.testing.assert_close(
        rotated_tensor,
        rotation @ tensor @ rotation.mT,
        atol=5.0e-12,
        rtol=5.0e-12,
    )


def test_reference_free_frame_is_equivariant_modulo_octahedral_group() -> None:
    head = AtomwiseReferenceFreeFrame(
        4,
        3,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.05,
        seed_scale=1.0,
        output_scale=0.1,
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        requires_grad=True,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    scalar = torch.randn(4, 4, 1)
    vector = torch.randn(4, 3, 3)
    tensor = torch.randn(4, 2, 5)
    frame, diagnostics = head(scalar, vector, tensor, positions, numbers)
    assert bool((diagnostics["frame_axis_gate"] > 0.1).all())
    assert bool((diagnostics["frame_transverse_gate"] > 0.1).all())

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_positions = positions @ rotation.mT
    # The residual projections are exactly zero at initialization, so the
    # feature values do not enter this geometric-seed equivariance test.
    rotated_frame, _ = head(scalar, vector, tensor, rotated_positions, numbers)
    relative = (rotation @ frame).mT @ rotated_frame
    octahedral = proper_octahedral_rotations(dtype=relative.dtype)
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-10
    torch.testing.assert_close(
        rotated_frame,
        rotation @ frame,
        rtol=2.0e-10,
        atol=2.0e-10,
    )


def test_sg1_l2_frame_is_translation_invariant_and_equivariant_modulo_octahedral() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseSG1L2Frame(
        3,
        sg1_scale=1.0 / 30.0,
        output_scale=0.1,
        degeneracy_tau=1.0e-6,
        laboratory_salt_scale=1.0e-8,
    ).double()
    with torch.no_grad():
        head.tensor_projection.copy_(torch.tensor((0.2, -0.1, 0.3)))
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    numbers = torch.tensor([6, 8, 1, 1])
    tensor_direction = torch.randn(4, 3, 3, generator=generator)
    tensor_direction = tensor_direction / torch.linalg.vector_norm(
        tensor_direction, dim=-1, keepdim=True
    )
    tensor = o3.spherical_harmonics(2, tensor_direction, normalize=True, normalization="component")
    frame, diagnostics = head(tensor, positions, numbers)
    translated, _ = head(tensor, positions + torch.tensor((4.0, -2.0, 1.5)), numbers)
    relative_translation = frame.mT @ translated
    octahedral = proper_octahedral_rotations(dtype=frame.dtype)
    translation_error = (
        torch.linalg.matrix_norm(
            relative_translation[:, None] - octahedral[None], dim=(-2, -1)
        )
        .min(dim=1)
        .values
    )
    assert float(translation_error.max()) < 2.0e-10

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_tensor = o3.spherical_harmonics(
        2,
        tensor_direction @ rotation.mT,
        normalize=True,
        normalization="component",
    )
    rotated_frame, rotated_diagnostics = head(
        rotated_tensor,
        positions @ rotation.mT,
        numbers,
    )
    relative = (rotation @ frame).mT @ rotated_frame
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-9
    assert float(diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-12
    assert float(rotated_diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-12


def test_global_sg1_frame_is_deterministic_salt_free_and_equivariant() -> None:
    head = AtomwiseGlobalSG1Frame().double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    numbers = torch.tensor([6, 8, 1, 1])
    unused_features = torch.randn(4, 3, 5)
    frame, diagnostics = head(unused_features, positions, numbers)
    assert sum(parameter.numel() for parameter in head.parameters()) == 0
    assert "frame_laboratory_salt_gate" not in diagnostics
    torch.testing.assert_close(frame, frame[0].expand_as(frame))

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_frame, _ = head(
        torch.randn_like(unused_features), positions @ rotation.mT, numbers
    )
    relative = (rotation @ frame).mT @ rotated_frame
    octahedral = proper_octahedral_rotations(dtype=frame.dtype)
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-9


def test_global_sg1_two_vector_starts_on_seed_with_zero_residual_jet() -> None:
    head = AtomwiseGlobalSG1TwoVectorFrame(3, output_scale=1.0).double()
    seed = AtomwiseGlobalSG1Frame().double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    numbers = torch.tensor([6, 8, 1, 1])
    vector_a = torch.randn(4, 3, 3)
    vector_b = torch.randn_like(vector_a)
    tangent = torch.randn_like(positions)

    def evaluate(value: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        return head(vector, value, numbers)[0]

    frame_a, jet_a = torch.func.jvp(
        lambda value: evaluate(value, vector_a),
        (positions,),
        (tangent,),
    )
    frame_b, jet_b = torch.func.jvp(
        lambda value: evaluate(value, vector_b),
        (positions,),
        (tangent,),
    )
    seed_frame = seed(vector_a, positions, numbers)[0]
    torch.testing.assert_close(frame_a, seed_frame, atol=2.0e-12, rtol=2.0e-12)
    torch.testing.assert_close(frame_b, seed_frame, atol=2.0e-12, rtol=2.0e-12)
    # Changing arbitrary backbone features cannot change the cold value or
    # nuclear jet: only the deterministic SG-1 seed is active initially.
    torch.testing.assert_close(jet_a, jet_b, atol=2.0e-12, rtol=2.0e-12)
    assert "frame_laboratory_salt_gate" not in head(vector_a, positions, numbers)[1]

    cotangent = torch.randn_like(frame_a)
    objective = (head(vector_a, positions, numbers)[0] * cotangent).sum()
    gradients = torch.autograd.grad(objective, tuple(head.parameters()))
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert any(float(gradient.abs().max()) > 0.0 for gradient in gradients)


def test_sg1_l2_salt_makes_exact_spherical_top_frame_and_mixed_jet_finite() -> None:
    head = AtomwiseSG1L2Frame(
        2,
        sg1_scale=1.0 / 30.0,
        output_scale=0.1,
        degeneracy_tau=1.0e-3,
        laboratory_salt_scale=1.0e-4,
    ).double()
    positions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        requires_grad=True,
    )
    tensor = torch.zeros(6, 2, 5)
    frame, diagnostics = head(tensor, positions, torch.ones(6, dtype=torch.long))
    (gradient,) = torch.autograd.grad(frame.sum(), positions, create_graph=True)
    (mixed,) = torch.autograd.grad(gradient.square().sum(), positions)
    assert bool(torch.isfinite(frame).all())
    assert bool(torch.isfinite(gradient).all())
    assert bool(torch.isfinite(mixed).all())
    torch.testing.assert_close(
        diagnostics["frame_laboratory_salt_gate"],
        torch.ones(6),
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    assert float(diagnostics["frame_final_eigengap"].min()) > 0.0


def test_sg1_l2_learned_residual_has_zero_value_and_first_geometry_jet() -> None:
    head = AtomwiseSG1L2Frame(
        3,
        sg1_scale=1.0 / 30.0,
        output_scale=0.1,
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    tangent = torch.randn_like(positions)
    numbers = torch.tensor([6, 8, 1, 1])
    tensor_a = torch.randn(4, 3, 5)
    tensor_b = torch.randn_like(tensor_a)

    frame_a, jet_a = torch.func.jvp(
        lambda value: head(tensor_a, value, numbers)[0],
        (positions,),
        (tangent,),
    )
    frame_b, jet_b = torch.func.jvp(
        lambda value: head(tensor_b, value, numbers)[0],
        (positions,),
        (tangent,),
    )
    torch.testing.assert_close(frame_a, frame_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(jet_a, jet_b, atol=0.0, rtol=0.0)
    objective = (head(tensor_a, positions, numbers)[0] * torch.randn(4, 3, 3)).sum()
    (projection_gradient,) = torch.autograd.grad(objective, head.tensor_projection)
    assert float(torch.linalg.vector_norm(projection_gradient)) > 0.0


def test_sg1_l2_frame_forward_mixed_ad_matches_reverse_authority() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseSG1L2Frame(
        3,
        sg1_scale=1.0 / 30.0,
        output_scale=0.1,
        degeneracy_tau=1.0e-5,
        laboratory_salt_scale=1.0e-6,
    ).double()
    with torch.no_grad():
        head.tensor_projection.normal_(0.0, 0.02, generator=generator)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        requires_grad=True,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    tensor = torch.randn(4, 3, 5, generator=generator)
    direction = torch.randn_like(positions, generator=generator)
    cotangent = torch.randn(4, 3, 3, generator=generator)

    frame = head(tensor, positions, numbers)[0]
    position_gradient = torch.autograd.grad(
        (frame * cotangent).sum(), positions, create_graph=True
    )[0]
    reverse_objective = (position_gradient * direction).sum()
    (reverse,) = torch.autograd.grad(reverse_objective, head.tensor_projection)

    _, frame_dot = torch.func.jvp(
        lambda value: head(tensor, value, numbers)[0],
        (positions,),
        (direction,),
    )
    forward_objective = (frame_dot * cotangent).sum()
    (forward,) = torch.autograd.grad(forward_objective, head.tensor_projection)
    cosine = torch.nn.functional.cosine_similarity(reverse, forward, dim=0)
    relative = torch.linalg.vector_norm(reverse - forward) / (
        torch.linalg.vector_norm(reverse).clamp_min(1.0e-30)
    )
    assert float(cosine) > 0.999999
    assert float(relative) < 1.0e-3


def test_learned_l2_salt_frame_has_identity_value_and_zero_geometry_jet() -> None:
    head = AtomwiseLearnedL2SaltFrame(
        3,
        output_scale=0.1,
        degeneracy_tau=1.0e-3,
        laboratory_salt_scale=3.0e-3,
    ).double()
    positions = torch.tensor(
        [
            [0.8, 0.2, -0.1],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    tangent = torch.randn_like(positions)
    numbers = torch.tensor([6, 8, 1, 1])

    def frame_from_positions(value: torch.Tensor) -> torch.Tensor:
        direction = value / torch.linalg.vector_norm(value, dim=-1, keepdim=True)
        base = o3.spherical_harmonics(
            2, direction, normalize=True, normalization="component"
        )
        features = torch.stack((base, 0.7 * base, -0.2 * base), dim=-2)
        return head(features, value, numbers)[0]

    frame, frame_dot = torch.func.jvp(
        frame_from_positions,
        (positions,),
        (tangent,),
    )
    identity = torch.eye(3, dtype=frame.dtype).expand_as(frame)
    torch.testing.assert_close(frame, identity, atol=2.0e-12, rtol=2.0e-12)
    torch.testing.assert_close(frame_dot, torch.zeros_like(frame_dot), atol=0.0, rtol=0.0)

    features = torch.randn(4, 3, 5)
    objective = (head(features, positions, numbers)[0] * torch.randn(4, 3, 3)).sum()
    (projection_gradient,) = torch.autograd.grad(objective, head.tensor_projection)
    assert float(torch.linalg.vector_norm(projection_gradient)) > 0.0


def test_learned_l2_salt_fades_to_equivariant_frame_modulo_octahedral() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseLearnedL2SaltFrame(
        3,
        output_scale=1.0,
        degeneracy_tau=1.0e-5,
        laboratory_salt_scale=1.0e-3,
    ).double()
    with torch.no_grad():
        head.tensor_projection.copy_(torch.tensor((0.4, -0.3, 0.2)))
    positions = torch.tensor(
        [
            [0.8, 0.2, -0.1],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    numbers = torch.tensor([6, 8, 1, 1])
    tensor_direction = torch.randn(4, 3, 3, generator=generator)
    tensor_direction = tensor_direction / torch.linalg.vector_norm(
        tensor_direction, dim=-1, keepdim=True
    )
    tensor = o3.spherical_harmonics(
        2, tensor_direction, normalize=True, normalization="component"
    )
    frame, diagnostics = head(tensor, positions, numbers)

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_tensor = o3.spherical_harmonics(
        2,
        tensor_direction @ rotation.mT,
        normalize=True,
        normalization="component",
    )
    rotated_frame, rotated_diagnostics = head(
        rotated_tensor,
        positions @ rotation.mT,
        numbers,
    )
    relative = (rotation @ frame).mT @ rotated_frame
    octahedral = proper_octahedral_rotations(dtype=relative.dtype)
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-12
    assert float(rotated_diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-12
    assert float(error.max()) < 2.0e-9


def test_learned_l2_salt_forward_mixed_ad_matches_reverse_authority() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseLearnedL2SaltFrame(
        3,
        output_scale=0.1,
        degeneracy_tau=1.0e-3,
        laboratory_salt_scale=3.0e-3,
    ).double()
    with torch.no_grad():
        head.tensor_projection.normal_(0.0, 0.02, generator=generator)
    positions = torch.tensor(
        [
            [0.8, 0.2, -0.1],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        requires_grad=True,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    direction = torch.randn_like(positions, generator=generator)
    cotangent = torch.randn(4, 3, 3, generator=generator)

    def frame_from_positions(value: torch.Tensor) -> torch.Tensor:
        unit = value / torch.linalg.vector_norm(value, dim=-1, keepdim=True)
        base = o3.spherical_harmonics(
            2, unit, normalize=True, normalization="component"
        )
        features = torch.stack((base, 0.7 * base, -0.2 * base), dim=-2)
        return head(features, value, numbers)[0]

    frame = frame_from_positions(positions)
    position_gradient = torch.autograd.grad(
        (frame * cotangent).sum(), positions, create_graph=True
    )[0]
    reverse_objective = (position_gradient * direction).sum()
    (reverse,) = torch.autograd.grad(reverse_objective, head.tensor_projection)

    _, frame_dot = torch.func.jvp(
        frame_from_positions,
        (positions,),
        (direction,),
    )
    forward_objective = (frame_dot * cotangent).sum()
    (forward,) = torch.autograd.grad(forward_objective, head.tensor_projection)
    cosine = torch.nn.functional.cosine_similarity(reverse, forward, dim=0)
    relative = torch.linalg.vector_norm(reverse - forward) / (
        torch.linalg.vector_norm(reverse).clamp_min(1.0e-30)
    )
    assert float(cosine) > 0.999999
    assert float(relative) < 1.0e-3


def test_salted_two_vector_frame_has_identity_value_and_zero_geometry_jet() -> None:
    head = AtomwiseSaltedTwoVectorFrame(
        3,
        output_scale=1.0,
        degeneracy_tau=0.3,
        laboratory_salt_scale=1.0,
    ).double()
    positions = torch.tensor(
        [
            [0.8, 0.2, -0.1],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ]
    )
    tangent = torch.randn_like(positions)

    def frame_from_positions(value: torch.Tensor) -> torch.Tensor:
        first = value.roll(-1, dims=0) - value
        second = value.roll(-2, dims=0) - value
        third = value.roll(1, dims=0) - value
        features = torch.stack((first, second, third), dim=1)
        return head(features)[0]

    frame, frame_dot = torch.func.jvp(
        frame_from_positions,
        (positions,),
        (tangent,),
    )
    identity = torch.eye(3, dtype=frame.dtype).expand_as(frame)
    torch.testing.assert_close(frame, identity, atol=0.0, rtol=0.0)
    torch.testing.assert_close(frame_dot, torch.zeros_like(frame_dot), atol=0.0, rtol=0.0)

    features = torch.randn(4, 3, 3)
    objective = (head(features)[0] * torch.randn(4, 3, 3)).sum()
    gradients = torch.autograd.grad(
        objective,
        (head.first_projection, head.second_projection),
    )
    assert all(float(torch.linalg.vector_norm(value)) > 0.0 for value in gradients)


def test_equivariant_two_vector_frame_is_immediately_active_and_covariant() -> None:
    generator = torch.Generator().manual_seed(20260805)
    head = AtomwiseEquivariantTwoVectorFrame(
        5,
        8,
        epsilon=1.0e-10,
    ).double()
    scalar = torch.randn(6, 5, 1, generator=generator)
    vector = torch.randn(6, 8, 3, generator=generator)
    frame, diagnostics = head(scalar, vector)

    gram = head.global_coefficients @ head.global_coefficients.mT
    torch.testing.assert_close(
        gram,
        torch.eye(2, dtype=gram.dtype),
        atol=2.0e-7,
        rtol=2.0e-7,
    )
    assert float(diagnostics["frame_first_norm"].min()) > 0.0
    assert float(diagnostics["frame_second_norm"].min()) > 0.0
    assert float(diagnostics["frame_activation"].min()) == 1.0

    rotation = o3.rand_matrix(dtype=vector.dtype)
    rotated, rotated_diagnostics = head(
        scalar,
        torch.einsum("ij,...cj->...ci", rotation, vector),
    )
    torch.testing.assert_close(
        rotated,
        rotation @ frame,
        atol=3.0e-9,
        rtol=3.0e-9,
    )
    torch.testing.assert_close(
        rotated_diagnostics["frame_first_norm"],
        diagnostics["frame_first_norm"],
    )
    torch.testing.assert_close(
        rotated_diagnostics["frame_second_norm"],
        diagnostics["frame_second_norm"],
    )

    objective = (frame * torch.randn(frame.shape, generator=generator)).sum()
    names = tuple(name for name, _ in head.named_parameters())
    gradients = torch.autograd.grad(objective, tuple(head.parameters()), allow_unused=True)
    by_name = dict(zip(names, gradients, strict=True))
    assert all(value is None or bool(torch.isfinite(value).all()) for value in gradients)
    assert float(torch.linalg.vector_norm(by_name["global_coefficients"])) > 0.0
    assert float(torch.linalg.vector_norm(by_name["conditioned_coefficients.weight"])) > 0.0
    assert float(torch.linalg.vector_norm(by_name["conditioned_coefficients.bias"])) > 0.0


def test_equivariant_two_vector_direct_cdf_grid_is_rigidly_covariant(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    torch.manual_seed(20261114)
    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="equivariant-two-vector",
        ),
        backbone=_StickTestHub(),
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ]
    )
    rotation = o3.rand_matrix(dtype=positions.dtype)
    coordinates, weights, _ = controller(positions, template)
    rotated_coordinates, rotated_weights, _ = controller(
        positions @ rotation.mT,
        template,
    )
    relative = coordinates - positions[template.parent_atoms]
    rotated_relative = rotated_coordinates - (positions @ rotation.mT)[
        template.parent_atoms
    ]
    torch.testing.assert_close(
        rotated_relative,
        relative @ rotation.mT,
        # The injected test backbone deliberately emits FP32 irreps.  The
        # complete grid is formed in FP64, but rotating the FP32 features in
        # a different contraction order leaves FP32 round-off on coordinates
        # of up to 12 Bohr: at most 9.1e-6 Bohr over 400 random controllers
        # and rotations.  A broken frame gives errors of order 1 Bohr.
        atol=2.0e-5,
        rtol=5.0e-5,
    )
    torch.testing.assert_close(rotated_weights, weights, atol=5.0e-10, rtol=5.0e-6)


def test_l1_lie_direct_cdf_is_invariant_to_body_frame_gauge(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    """A signed-axis body-gauge change cancels after lab pullback."""

    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="l1-lie",
            frame_maximum_angle_degrees=44.0,
            frame_output_scale=0.1,
        ),
        backbone=_StickTestHub(),
    ).double()
    generator = torch.Generator().manual_seed(20260805)
    with torch.no_grad():
        for parameter in controller.parameters():
            parameter.add_(
                0.01
                * torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
            )

    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, _ = controller(positions, template)
    point_index = template.point_index
    valid = template.structured_valid_mask
    gauge_points = point_index[valid]

    def physical_objective(point: torch.Tensor, measure: torch.Tensor) -> torch.Tensor:
        return (
            measure
            * (point.square().sum(dim=-1) + 0.03 * torch.sin(point).sum(dim=-1))
        ).sum()

    base_objective = physical_objective(coordinates, weights)
    parameters = tuple(controller.parameters())
    base_gradient = torch.autograd.grad(
        base_objective,
        (positions, *parameters),
        retain_graph=True,
    )
    base_flat = torch.cat([value.reshape(-1) for value in base_gradient[1:]])
    group = proper_octahedral_rotations(dtype=positions.dtype)
    permutations = lebedev_octahedral_permutations(template.lebedev_directions[0])
    for gauge, group_permutation in zip(group, permutations, strict=True):
        gauged_positions = (positions.detach() @ gauge).requires_grad_(True)
        gauged_coordinates, gauged_weights, _ = controller(gauged_positions, template)
        pulled_coordinates = gauged_coordinates @ gauge.mT
        mapped_index = point_index.clone()
        for atom in range(point_index.shape[0]):
            mapped_index[atom] = point_index[atom].index_select(0, group_permutation)
        base_points = mapped_index[valid]
        torch.testing.assert_close(
            pulled_coordinates[gauge_points],
            coordinates[base_points],
            atol=8.0e-6,
            rtol=8.0e-5,
        )
        torch.testing.assert_close(
            gauged_weights[gauge_points],
            weights[base_points],
            atol=5.0e-10,
            rtol=8.0e-6,
        )
        gauge_objective = physical_objective(pulled_coordinates, gauged_weights)
        gauge_gradient = torch.autograd.grad(
            gauge_objective,
            (gauged_positions, *parameters),
        )
        torch.testing.assert_close(
            gauge_gradient[0] @ gauge.mT,
            base_gradient[0],
            atol=2.0e-5,
            rtol=2.0e-4,
        )
        gauge_flat = torch.cat([value.reshape(-1) for value in gauge_gradient[1:]])
        cosine = torch.nn.functional.cosine_similarity(base_flat, gauge_flat, dim=0)
        relative = torch.linalg.vector_norm(
            gauge_flat - base_flat
        ) / torch.linalg.vector_norm(base_flat).clamp_min(1.0e-30)
        assert float(cosine) > 0.999999
        assert float(relative) < 1.0e-3


def test_salted_two_vector_frame_fades_to_equivariant_frame() -> None:
    generator = torch.Generator().manual_seed(20260805)
    head = AtomwiseSaltedTwoVectorFrame(
        3,
        output_scale=1.0,
        degeneracy_tau=1.0e-3,
        laboratory_salt_scale=1.0,
    ).double()
    with torch.no_grad():
        head.first_projection.copy_(torch.tensor((1.2, -0.7, 0.5)))
        head.second_projection.copy_(torch.tensor((-0.3, 1.1, 0.8)))
    features = torch.randn(4, 3, 3, generator=generator)
    frame, diagnostics = head(features)
    rotation = o3.rand_matrix(dtype=features.dtype)
    rotated_frame, rotated_diagnostics = head(features @ rotation.mT)
    torch.testing.assert_close(
        rotated_frame,
        rotation @ frame,
        atol=3.0e-9,
        rtol=3.0e-9,
    )
    assert float(diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-10
    assert float(rotated_diagnostics["frame_laboratory_salt_gate"].max()) < 1.0e-10


def test_salted_two_vector_forward_mixed_ad_matches_reverse_authority() -> None:
    generator = torch.Generator().manual_seed(20260805)
    head = AtomwiseSaltedTwoVectorFrame(
        3,
        output_scale=1.0,
        degeneracy_tau=0.3,
        laboratory_salt_scale=1.0,
    ).double()
    with torch.no_grad():
        head.first_projection.normal_(0.0, 0.15, generator=generator)
        head.second_projection.normal_(0.0, 0.15, generator=generator)
    positions = torch.tensor(
        [
            [0.8, 0.2, -0.1],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        requires_grad=True,
    )
    direction = torch.randn(positions.shape, generator=generator)
    cotangent = torch.randn(4, 3, 3, generator=generator)
    parameters = (head.first_projection, head.second_projection)

    def frame_from_positions(value: torch.Tensor) -> torch.Tensor:
        first = value.roll(-1, dims=0) - value
        second = value.roll(-2, dims=0) - value
        third = value.roll(1, dims=0) - value
        return head(torch.stack((first, second, third), dim=1))[0]

    frame = frame_from_positions(positions)
    position_gradient = torch.autograd.grad(
        (frame * cotangent).sum(), positions, create_graph=True
    )[0]
    reverse_objective = (position_gradient * direction).sum()
    reverse = torch.autograd.grad(reverse_objective, parameters)

    _, frame_dot = torch.func.jvp(
        frame_from_positions,
        (positions,),
        (direction,),
    )
    forward_objective = (frame_dot * cotangent).sum()
    forward = torch.autograd.grad(forward_objective, parameters)
    reverse_flat = torch.cat([value.reshape(-1) for value in reverse])
    forward_flat = torch.cat([value.reshape(-1) for value in forward])
    cosine = torch.nn.functional.cosine_similarity(reverse_flat, forward_flat, dim=0)
    relative = torch.linalg.vector_norm(reverse_flat - forward_flat) / (
        torch.linalg.vector_norm(reverse_flat).clamp_min(1.0e-30)
    )
    assert float(cosine) > 0.999999
    assert float(relative) < 1.0e-3


def test_reference_free_learned_l1_l2_residual_is_equivariant() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseReferenceFreeFrame(
        4,
        3,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.05,
        seed_scale=1.0,
        output_scale=0.1,
    ).double()
    with torch.no_grad():
        head.vector_coefficients.bias.copy_(torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64))
        head.tensor_coefficients.bias.copy_(torch.tensor([0.15, -0.25], dtype=torch.float64))
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        dtype=torch.float64,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    scalar = torch.randn(4, 4, 1, dtype=torch.float64, generator=generator)
    vector = torch.randn(4, 3, 3, dtype=torch.float64, generator=generator)
    tensor_direction = torch.randn(4, 2, 3, dtype=torch.float64, generator=generator)
    tensor_direction = tensor_direction / torch.linalg.vector_norm(
        tensor_direction, dim=-1, keepdim=True
    )
    tensor = o3.spherical_harmonics(2, tensor_direction, normalize=True, normalization="component")
    frame, _ = head(scalar, vector, tensor, positions, numbers)

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_frame, _ = head(
        scalar,
        vector @ rotation.mT,
        o3.spherical_harmonics(
            2,
            tensor_direction @ rotation.mT,
            normalize=True,
            normalization="component",
        ),
        positions @ rotation.mT,
        numbers,
    )
    relative = (rotation @ frame).mT @ rotated_frame
    octahedral = proper_octahedral_rotations(dtype=relative.dtype)
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-10


def test_atom_feature_l1_l2_frame_is_equivariant_without_neighbor_pooling() -> None:
    generator = torch.Generator().manual_seed(20260805)
    head = AtomwiseFeatureL1L2Frame(4, 5, 3).double()
    scalar = torch.randn(6, 4, 1, dtype=torch.float64, generator=generator)
    vector_direction = torch.randn(6, 5, 3, dtype=torch.float64, generator=generator)
    tensor_direction = torch.randn(6, 3, 3, dtype=torch.float64, generator=generator)
    tensor_direction = tensor_direction / torch.linalg.vector_norm(
        tensor_direction, dim=-1, keepdim=True
    )
    tensor = o3.spherical_harmonics(
        2, tensor_direction, normalize=True, normalization="component"
    )
    frame, diagnostics = head(scalar, vector_direction, tensor)

    rotation = o3.rand_matrix(dtype=torch.float64)
    rotated_frame, rotated_diagnostics = head(
        scalar,
        vector_direction @ rotation.mT,
        o3.spherical_harmonics(
            2,
            tensor_direction @ rotation.mT,
            normalize=True,
            normalization="component",
        ),
    )
    torch.testing.assert_close(rotated_frame, rotation @ frame, atol=3.0e-10, rtol=3.0e-10)
    torch.testing.assert_close(
        rotated_diagnostics["frame_first_norm"],
        diagnostics["frame_first_norm"],
        atol=3.0e-10,
        rtol=3.0e-10,
    )
    assert not bool(diagnostics["frame_degenerate"].any())


def test_atom_feature_l1_l2_frame_rejects_unresolved_l2_instead_of_switching() -> None:
    head = AtomwiseFeatureL1L2Frame(2, 2, 1).double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    vector = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float64,
    )
    tensor = torch.zeros(1, 1, 5, dtype=torch.float64)

    with pytest.raises(RuntimeError, match=r"physical-frame fallback is disabled: .*tensor=1"):
        head(scalar, vector, tensor)


def test_atom_feature_l1_l2_frame_rejects_unresolved_principal_axis() -> None:
    head = AtomwiseFeatureL1L2Frame(2, 2, 1).double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    vector = torch.zeros(1, 2, 3, dtype=torch.float64)
    tensor_direction = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float64)
    tensor = o3.spherical_harmonics(
        2, tensor_direction, normalize=True, normalization="component"
    )

    with pytest.raises(RuntimeError, match=r"physical-frame fallback is disabled: principal=1"):
        head(scalar, vector, tensor)


def test_atom_feature_l1_l2_frame_rejects_unresolved_eigenline_gauge() -> None:
    head = AtomwiseFeatureL1L2Frame(2, 2, 1).double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    # Equal channels retain the deterministic principal mixture while
    # cancelling the independent second-vector mixture.
    vector = torch.tensor(
        [[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    tensor_direction = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float64)
    tensor = o3.spherical_harmonics(
        2, tensor_direction, normalize=True, normalization="component"
    )

    with pytest.raises(RuntimeError, match=r"physical-frame fallback is disabled: .*eigenline=1"):
        head(scalar, vector, tensor)


def test_atom_feature_l1_l2_frame_uses_well_conditioned_negative_eigenline() -> None:
    head = AtomwiseFeatureL1L2Frame(2, 2, 1).double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    root_half = 2.0**-0.5
    # The deterministic DCT rows form principal=(v0+v1) and tie=(v0-v1).
    # Make the principal z and tie y.  The positive transverse eigenline is
    # x and the negative one y, so only the quotient-equivalent negative
    # representative is well conditioned.
    vector = torch.tensor(
        [[[0.0, root_half, root_half], [0.0, -root_half, root_half]]],
        dtype=torch.float64,
    )
    tensor_direction = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float64)
    tensor = o3.spherical_harmonics(
        2, tensor_direction, normalize=True, normalization="component"
    )

    frame, diagnostics = head(scalar, vector, tensor)

    assert torch.isfinite(frame).all()
    assert float(diagnostics["frame_positive_eigenline_strength"].detach().max()) < 1.0e-12
    assert float(diagnostics["frame_negative_eigenline_strength"].detach().min()) > 0.1
    assert float(diagnostics["frame_positive_eigenline_fraction"].detach()) == 0.0
    torch.testing.assert_close(frame.mT @ frame, torch.eye(3, dtype=frame.dtype)[None])
    torch.testing.assert_close(torch.linalg.det(frame), torch.ones(1, dtype=frame.dtype))

    positive_vector = torch.tensor(
        [[[root_half, 0.0, root_half], [-root_half, 0.0, root_half]]],
        dtype=torch.float64,
    )
    positive_frame, positive_diagnostics = head(scalar, positive_vector, tensor)
    assert float(positive_diagnostics["frame_positive_eigenline_fraction"].detach()) == 1.0
    quotient_action = positive_frame.mT @ frame
    torch.testing.assert_close(
        quotient_action.abs().sum(dim=-1), torch.ones(1, 3, dtype=frame.dtype)
    )
    torch.testing.assert_close(
        quotient_action.abs().sum(dim=-2), torch.ones(1, 3, dtype=frame.dtype)
    )
    torch.testing.assert_close(
        torch.linalg.det(quotient_action), torch.ones(1, dtype=frame.dtype)
    )


def test_reference_free_lie_has_zero_residual_jet_and_is_equivariant() -> None:
    generator = torch.Generator().manual_seed(20260805)
    head = AtomwiseReferenceFreeLieFrame(
        4,
        3,
        2,
        cutoff_bohr=12.0,
        strength_threshold=0.05,
        seed_scale=1.0,
        output_scale=0.1,
        maximum_angle_degrees=44.0,
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    scalar = torch.randn(4, 4, 1, dtype=torch.float64, generator=generator)
    vector = torch.randn(4, 3, 3, dtype=torch.float64, generator=generator)
    tensor_direction = torch.randn(4, 2, 3, dtype=torch.float64, generator=generator)
    tensor_direction = tensor_direction / torch.linalg.vector_norm(
        tensor_direction, dim=-1, keepdim=True
    )
    tensor = o3.spherical_harmonics(2, tensor_direction, normalize=True, normalization="component")
    frame, diagnostics = head(scalar, vector, tensor, positions, numbers)
    seed, _ = head.seed_frame(scalar, vector, tensor, positions, numbers)
    torch.testing.assert_close(frame, seed, rtol=0.0, atol=0.0)
    (frame_jet,) = torch.autograd.grad(frame.sum(), positions, retain_graph=True)
    (seed_jet,) = torch.autograd.grad(seed.sum(), positions, retain_graph=True)
    torch.testing.assert_close(frame_jet, seed_jet, rtol=1.0e-12, atol=1.0e-12)
    assert torch.equal(
        diagnostics["frame_residual_rotation_angle"],
        torch.zeros_like(diagnostics["frame_residual_rotation_angle"]),
    )

    rotation = o3.rand_matrix(dtype=positions.dtype)
    rotated_frame, _ = head(
        scalar,
        vector @ rotation.mT,
        o3.spherical_harmonics(
            2,
            tensor_direction @ rotation.mT,
            normalize=True,
            normalization="component",
        ),
        positions @ rotation.mT,
        numbers,
    )
    relative = (rotation @ frame).mT @ rotated_frame
    octahedral = proper_octahedral_rotations(dtype=relative.dtype)
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-10

    # Once the equivariant residual is nonzero, the same covariance must hold.
    with torch.no_grad():
        head.residual.coefficients.bias.copy_(
            torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64)
        )
    learned, learned_diagnostics = head(scalar, vector, tensor, positions, numbers)
    assert float(learned_diagnostics["frame_residual_rotation_angle"].max()) > 0.0
    learned_rotated, _ = head(
        scalar,
        vector @ rotation.mT,
        o3.spherical_harmonics(
            2,
            tensor_direction @ rotation.mT,
            normalize=True,
            normalization="component",
        ),
        positions @ rotation.mT,
        numbers,
    )
    relative = (rotation @ learned).mT @ learned_rotated
    error = (
        torch.linalg.matrix_norm(relative[:, None] - octahedral[None], dim=(-2, -1))
        .min(dim=1)
        .values
    )
    assert float(error.max()) < 2.0e-10


@pytest.mark.parametrize("atoms", (1, 2, 4, 6))
def test_reference_free_frame_symmetric_limits_have_finite_gated_jet(
    atoms: int,
) -> None:
    head = AtomwiseReferenceFreeFrame(
        2,
        2,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.1,
        seed_scale=1.0,
        output_scale=0.1,
    ).double()
    if atoms == 1:
        positions = torch.zeros(1, 3)
    else:
        angle = 2.0 * torch.pi * torch.arange(atoms) / atoms
        positions = torch.stack(
            (torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)),
            dim=-1,
        )
    positions.requires_grad_(True)
    scalar = torch.zeros(atoms, 2, 1)
    vector = torch.zeros(atoms, 2, 3)
    tensor = torch.zeros(atoms, 2, 5)
    frame, diagnostics = head(
        scalar,
        vector,
        tensor,
        positions,
        torch.ones(atoms, dtype=torch.long),
    )
    gated_oriented_operator = (
        diagnostics["frame_axis_gate"] * diagnostics["frame_transverse_gate"]
    )[..., None, None] * frame
    (gradient,) = torch.autograd.grad(gated_oriented_operator.sum(), positions, create_graph=True)
    assert bool(torch.isfinite(frame).all())
    assert bool(torch.isfinite(gradient).all())
    (mixed,) = torch.autograd.grad(gradient.square().sum(), positions, allow_unused=True)
    assert mixed is None or bool(torch.isfinite(mixed).all())


def test_reference_free_absolute_moment_floor_rejects_tetrahedral_axis() -> None:
    head = AtomwiseReferenceFreeFrame(
        2,
        2,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.1,
        seed_scale=1.0 / 30.0,
        output_scale=0.1,
        absolute_strength_floor=0.5,
    ).double()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, -1.0, -1.0],
         [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    numbers = torch.tensor([6, 1, 1, 1, 1])
    scalar = torch.zeros(5, 2, 1, dtype=torch.float64)
    vector = torch.zeros(5, 2, 3, dtype=torch.float64)
    tensor = torch.zeros(5, 2, 5, dtype=torch.float64)
    _frame, diagnostics = head(scalar, vector, tensor, positions, numbers)
    gate = diagnostics["frame_axis_gate"][0]
    assert float(gate.detach()) < 1.0e-6
    (gradient,) = torch.autograd.grad(gate, positions)
    assert bool(torch.isfinite(gradient).all())


def test_reference_free_frame_transverse_degeneracy_sweep_is_bounded() -> None:
    """Every representative derivative stays finite through exact degeneracy."""

    head = AtomwiseReferenceFreeFrame(
        2,
        2,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.1,
        seed_scale=1.0,
        output_scale=0.1,
    ).double()
    numbers = torch.ones(6, dtype=torch.long)
    scalar = torch.zeros(6, 2, 1)
    vector = torch.zeros(6, 2, 3)
    tensor = torch.zeros(6, 2, 5)
    gradient_norms = []
    mixed_norms = []
    transverse_strengths = []
    for epsilon in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 0.0):
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.7],
                [1.0 + epsilon, 0.0, 0.0],
                [-1.0 - epsilon, 0.0, 0.0],
                [0.0, 1.0 - epsilon, 0.0],
                [0.0, -1.0 + epsilon, 0.0],
            ],
            requires_grad=True,
        )
        frame, diagnostics = head(scalar, vector, tensor, positions, numbers)
        # Confidence now controls only the learned residual, not a quadrature
        # mixture.  Retain this probe as a conditioning diagnostic while the
        # Level-2/Level-3 counters define production fallback behavior.
        value = (
            diagnostics["frame_axis_gate"][0]
            * diagnostics["frame_transverse_gate"][0]
            * frame[0, 0, 0]
        )
        (gradient,) = torch.autograd.grad(value, positions, create_graph=True)
        (mixed,) = torch.autograd.grad(gradient.square().sum(), positions)
        assert bool(torch.isfinite(value))
        assert bool(torch.isfinite(gradient).all())
        assert bool(torch.isfinite(mixed).all())
        transverse_strengths.append(float(diagnostics["frame_second_norm"][0].detach()))
        gradient_norms.append(float(torch.linalg.vector_norm(gradient).detach()))
        mixed_norms.append(float(torch.linalg.vector_norm(mixed).detach()))

    assert transverse_strengths[-1] < 1.0e-12
    assert max(gradient_norms) < 10.0
    assert max(mixed_norms) < 1.0e3


@pytest.mark.parametrize(
    "frame_mode",
    (
        "global-sg1",
        "global-sg1-two-vector",
        "global-sg1-legacy-two-vector",
        "reference-free-l1-l2",
        "atom-feature-l1-l2",
        "reference-free-lie",
        "sg1-l2",
        "learned-l2-salt",
        "salted-two-vector",
        "equivariant-two-vector",
    ),
)
def test_reference_free_single_grid_preserves_native_point_count(
    ethanol_element_template: ConsistentLebedevGridTemplate,
    frame_mode: str,
) -> None:
    template = copy.deepcopy(ethanol_element_template)
    original_points = template.points
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=2,
            feature_widths=(4, 3, 2),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode=frame_mode,
        ),
        backbone=_ReferenceFrameTestHub(),
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    assert template.points == original_points
    assert coordinates.shape == (original_points, 3)
    assert weights.shape == (original_points,)
    assert "symmetry_operator_multiplier" not in diagnostics
    assert not getattr(template, "symmetry_operator_expanded", False)
    assert bool(torch.isfinite(coordinates).all())
    assert bool(torch.isfinite(weights).all())


def test_reference_free_learned_residual_has_zero_value_and_first_jet() -> None:
    head = AtomwiseReferenceFreeFrame(
        4,
        3,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.1,
        seed_scale=1.0 / 30.0,
        output_scale=0.1,
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        dtype=torch.float64,
    )
    tangent = torch.randn_like(positions)
    numbers = torch.tensor([6, 8, 1, 1])
    scalar_a = torch.randn(4, 4, 1, dtype=torch.float64)
    vector_a = torch.randn(4, 3, 3, dtype=torch.float64)
    tensor_a = torch.randn(4, 2, 5, dtype=torch.float64)
    scalar_b = torch.randn_like(scalar_a)
    vector_b = torch.randn_like(vector_a)
    tensor_b = torch.randn_like(tensor_a)

    def evaluate(
        value: torch.Tensor,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        return head(scalar, vector, tensor, value, numbers)[0]

    frame_a, jet_a = torch.func.jvp(
        lambda value: evaluate(value, scalar_a, vector_a, tensor_a),
        (positions,),
        (tangent,),
    )
    frame_b, jet_b = torch.func.jvp(
        lambda value: evaluate(value, scalar_b, vector_b, tensor_b),
        (positions,),
        (tangent,),
    )
    torch.testing.assert_close(frame_a, frame_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(jet_a, jet_b, atol=0.0, rtol=0.0)


def test_reference_free_frame_forward_mixed_ad_matches_reverse_authority() -> None:
    generator = torch.Generator().manual_seed(20260804)
    head = AtomwiseReferenceFreeFrame(
        4,
        3,
        2,
        cutoff_bohr=9.45,
        strength_threshold=0.1,
        seed_scale=1.0 / 30.0,
        output_scale=0.1,
    ).double()
    with torch.no_grad():
        head.vector_coefficients.weight.normal_(0.0, 0.02, generator=generator)
        head.tensor_coefficients.weight.normal_(0.0, 0.02, generator=generator)
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-0.4, 2.8, 0.7],
            [0.2, -0.6, 3.4],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    numbers = torch.tensor([6, 8, 1, 1])
    scalar = torch.randn(4, 4, 1, dtype=torch.float64, generator=generator)
    vector = torch.randn(4, 3, 3, dtype=torch.float64, generator=generator)
    tensor = torch.randn(4, 2, 5, dtype=torch.float64, generator=generator)
    direction = torch.randn(positions.shape, dtype=torch.float64, generator=generator)
    cotangent = torch.randn(4, 3, 3, dtype=torch.float64, generator=generator)
    parameters = tuple(head.parameters())

    frame = head(scalar, vector, tensor, positions, numbers)[0]
    position_gradient = torch.autograd.grad(
        (frame * cotangent).sum(), positions, create_graph=True
    )[0]
    reverse_objective = (position_gradient * direction).sum()
    reverse = torch.autograd.grad(reverse_objective, parameters, allow_unused=True)

    _, frame_dot = torch.func.jvp(
        lambda value: head(scalar, vector, tensor, value, numbers)[0],
        (positions,),
        (direction,),
    )
    forward_objective = (frame_dot * cotangent).sum()
    forward = torch.autograd.grad(forward_objective, parameters, allow_unused=True)
    reverse_flat = torch.cat([value.reshape(-1) for value in reverse if value is not None])
    forward_flat = torch.cat([value.reshape(-1) for value in forward if value is not None])
    cosine = torch.nn.functional.cosine_similarity(reverse_flat, forward_flat, dim=0)
    relative = torch.linalg.vector_norm(reverse_flat - forward_flat) / (
        torch.linalg.vector_norm(reverse_flat).clamp_min(1.0e-30)
    )
    assert float(cosine) > 0.999999
    assert float(relative) < 1.0e-3


@pytest.mark.parametrize("axis_to_isotropic", (False, True))
def test_reference_free_operator_mixture_conserves_each_parent_weight(
    ethanol_element_template: ConsistentLebedevGridTemplate,
    axis_to_isotropic: bool,
) -> None:
    template = copy.deepcopy(ethanol_element_template)
    original_points = template.points
    original_weight_sum = template.raw_weights.sum().detach().clone()
    expand_symmetry_averaged_template(template, axis_samples=2, isotropic_samples=2)
    assert template.points == 5 * original_points
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_parameters=True,
            l_max=2,
            feature_widths=(4, 3, 2),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            enable_frame_rotation=True,
            frame_mode="reference-free-l1-l2",
            frame_axis_samples=2,
            frame_isotropic_samples=2,
            frame_moment_absolute_floor=0.5 if axis_to_isotropic else 0.0,
            frame_axis_to_isotropic=axis_to_isotropic,
        ),
        backbone=_ReferenceFrameTestHub(),
    ).double()
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        requires_grad=True,
    )
    _coordinates, _weights, diagnostics = controller(positions, template)
    multiplier = diagnostics["symmetry_operator_multiplier"]
    structured = template.unpack_physical(multiplier).reshape(
        len(template.atomic_numbers),
        5,
        template.symmetry_original_directions,
        template.maximum_shells,
    )
    valid = template.unpack_physical(torch.ones_like(multiplier)).reshape_as(structured)
    copy_sum = structured.sum(dim=1)
    valid_parent = valid.sum(dim=1) > 0
    torch.testing.assert_close(
        copy_sum[valid_parent],
        torch.ones_like(copy_sum[valid_parent]),
        atol=3.0e-12,
        rtol=3.0e-12,
    )
    torch.testing.assert_close(
        torch.sum(template.raw_weights * multiplier),
        original_weight_sum,
        atol=3.0e-11,
        rtol=3.0e-11,
    )
    assert bool(torch.isfinite(diagnostics["frame_axis_gate"]).all())
    assert bool(torch.isfinite(diagnostics["frame_transverse_gate"]).all())


def test_reference_free_isotropic_design_is_nested_and_rotational(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    four = copy.deepcopy(ethanol_element_template)
    eight = copy.deepcopy(ethanol_element_template)
    expand_symmetry_averaged_template(four, axis_samples=2, isotropic_samples=4)
    expand_symmetry_averaged_template(eight, axis_samples=2, isotropic_samples=8)
    torch.testing.assert_close(
        four.symmetry_isotropic_rotations,
        eight.symmetry_isotropic_rotations[:4],
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    identity = torch.eye(3, dtype=eight.offsets.dtype)
    gram = eight.symmetry_isotropic_rotations.mT @ eight.symmetry_isotropic_rotations
    torch.testing.assert_close(
        gram,
        identity.expand_as(gram),
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    torch.testing.assert_close(
        torch.linalg.det(eight.symmetry_isotropic_rotations),
        torch.ones(8, dtype=eight.offsets.dtype),
        atol=1.0e-12,
        rtol=1.0e-12,
    )


def test_lebedev_50_has_all_proper_octahedral_permutations(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    directions = ethanol_element_template.lebedev_directions[0, :50]
    weights = ethanol_element_template.lebedev_weights[0, :50]
    permutations = lebedev_octahedral_permutations(directions)
    assert permutations.shape == (24, 50)
    expected = torch.arange(50)
    assert all(torch.equal(row.cpu().sort().values, expected) for row in permutations)
    torch.testing.assert_close(
        weights[permutations],
        weights.expand_as(permutations),
        atol=1.0e-14,
        rtol=1.0e-14,
    )


def test_direct_cdf_parameter_bounds_are_structural(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    radial = QuantileSpokeRadialMap(
        template,
        residual_log_scale=1.0,
        bins=8,
        direct_parameterization=True,
        height_logit_bound=2.0,
        derivative_log_bound=torch.log(torch.tensor(4.0)).item(),
        scale_log_bound=torch.log(torch.tensor(4.0)).item(),
    )
    raw = torch.full(
        (2, len(template.atomic_numbers), template.maximum_directions, 18),
        100.0,
    )
    scale, heights, derivatives = radial._chart_inputs(None, template, direct_parameters=raw)
    assert float(scale.max()) <= float(torch.log(torch.tensor(4.0))) + 1.0e-12
    realized_heights, realized_derivatives = radial.chart.cdf.parameters(heights, derivatives)
    torch.testing.assert_close(
        realized_heights.sum(dim=-1),
        torch.ones_like(realized_heights[..., 0]),
    )
    assert float(realized_derivatives.max()) <= 4.0 + 1.0e-12
    assert float(realized_derivatives.min()) >= 0.25 - 1.0e-12


def test_atomwise_frame_loads_legacy_checkpoint_as_fully_active() -> None:
    source = AtomwiseTwoVectorFrame(3, epsilon=1.0e-10)
    legacy = source.state_dict()
    legacy.pop("activation")
    restored = AtomwiseTwoVectorFrame(3, epsilon=1.0e-10)
    restored.load_state_dict(legacy, strict=True)
    torch.testing.assert_close(
        restored.activation,
        torch.ones_like(restored.activation),
        rtol=0.0,
        atol=0.0,
    )


def test_explicit_legacy_two_vector_frame_matches_fully_active_chart() -> None:
    features = torch.randn(5, 4, 3, dtype=torch.float64)
    activated = AtomwiseTwoVectorFrame(4, epsilon=1.0e-10).double()
    legacy = AtomwiseLegacyTwoVectorFrame(4, epsilon=1.0e-10).double()
    with torch.no_grad():
        activated.activation.fill_(1.0)
        activated.first_residual.copy_(legacy.first_residual)
        activated.second_residual.copy_(legacy.second_residual)
    frame_activated, _ = activated(features)
    frame_legacy, diagnostics = legacy(features)
    torch.testing.assert_close(frame_legacy, frame_activated, rtol=1.0e-15, atol=1.0e-15)
    torch.testing.assert_close(
        diagnostics["frame_activation"],
        torch.ones(5, dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_canonical_two_vector_starts_as_legacy_but_has_body_aware_tangent() -> None:
    features = torch.randn(5, 4, 3, dtype=torch.float64)
    legacy = AtomwiseLegacyTwoVectorFrame(4, epsilon=1.0e-10).double()
    canonical = AtomwiseCanonicalTwoVectorFrame(4, epsilon=1.0e-10).double()
    legacy_frame, _ = legacy(features)
    canonical_frame, _ = canonical(features)
    torch.testing.assert_close(canonical_frame, legacy_frame, rtol=1.0e-15, atol=1.0e-15)

    rotation = rotation_vector_to_matrix(
        torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64)
    )
    rotated = torch.einsum("ij,...cj->...ci", rotation, features)
    with torch.no_grad():
        canonical.first_projection[0, 0, 1] = 0.2
    original_frame, _ = canonical(features)
    rotated_frame, _ = canonical(rotated)
    # An unrestricted Cartesian projection is deliberately not equivariant
    # inside the already-canonicalized molecular body frame.
    assert not torch.allclose(
        rotated_frame,
        rotation @ original_frame,
        rtol=1.0e-8,
        atol=1.0e-8,
    )


def test_canonical_seeded_two_vector_has_identity_value_and_first_jet() -> None:
    generator = torch.Generator().manual_seed(20260805)
    features = torch.randn(5, 7, 1, dtype=torch.float64, generator=generator)
    tangent = torch.randn(5, 7, 1, dtype=torch.float64, generator=generator)
    controller = AtomwiseCanonicalSeededTwoVectorFrame(
        7, output_scale=0.1, epsilon=1.0e-10
    ).double()
    frame, frame_tangent = torch.func.jvp(controller, (features,), (tangent,))
    identity = torch.eye(3, dtype=torch.float64).expand(5, -1, -1)
    torch.testing.assert_close(frame[0], identity, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        frame_tangent[0], torch.zeros_like(identity), rtol=0.0, atol=0.0
    )

    objective = (frame[0] * torch.randn_like(frame[0])).sum()
    gradients = torch.autograd.grad(
        objective,
        (controller.first_projection.weight, controller.second_projection.weight),
    )
    assert all(torch.linalg.vector_norm(value) > 0 for value in gradients)


@pytest.mark.parametrize(
    "factory,parameter_names",
    (
        (
            lambda: AtomwiseCanonicalQuaternionFrame(
                7, output_scale=0.1, epsilon=1.0e-10
            ),
            ("projection.weight",),
        ),
        (
            lambda: AtomwiseCanonicalL2Frame(
                7, output_scale=0.1, epsilon=1.0e-10
            ),
            ("projection.weight",),
        ),
    ),
)
def test_canonical_alternative_frames_have_identity_value_and_first_jet(
    factory,
    parameter_names,
) -> None:
    generator = torch.Generator().manual_seed(20260805)
    features = torch.randn(5, 7, 1, dtype=torch.float64, generator=generator)
    tangent = torch.randn(5, 7, 1, dtype=torch.float64, generator=generator)
    controller = factory().double()
    primal, directional = torch.func.jvp(controller, (features,), (tangent,))
    identity = torch.eye(3, dtype=torch.float64).expand(5, -1, -1)
    torch.testing.assert_close(primal[0], identity, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        directional[0], torch.zeros_like(identity), rtol=0.0, atol=0.0
    )
    objective = (primal[0] * torch.randn_like(primal[0])).sum()
    named = dict(controller.named_parameters())
    gradients = torch.autograd.grad(objective, tuple(named[name] for name in parameter_names))
    assert all(torch.linalg.vector_norm(value) > 0 for value in gradients)


def test_canonical_component_mixers_are_identity_initialized(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    controller = HubSpokeGridController(
        ethanol_element_template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            quantile_direct_scale=True,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            canonical_feature_mixing=True,
        ),
        backbone=_StickTestHub(),
    ).double()
    features = controller.backbone.hub_features(
        torch.randn(
            len(ethanol_element_template.atomic_numbers),
            3,
            dtype=torch.float64,
        ),
        ethanol_element_template.atomic_numbers,
    )
    mixed = controller._mix_canonical_components(features)
    torch.testing.assert_close(mixed[0], features[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(mixed[1], features[1], rtol=0.0, atol=0.0)

    with torch.no_grad():
        controller.canonical_component_mixers[0][0, 0, 1] = 0.25
    changed = controller._mix_canonical_components(features)
    assert not torch.allclose(changed[1], features[1])


def test_learned_global_moment_frame_is_reference_free_and_covariant() -> None:
    positions = torch.tensor(
        (
            (0.3, 0.5, 0.2),
            (-1.0, -0.2, 0.8),
            (0.7, -0.4, -0.9),
            (0.2, 1.5, 0.0),
            (-1.8, 0.1, 0.2),
        ),
        dtype=torch.float64,
        requires_grad=True,
    )
    numbers = torch.tensor((6, 6, 8, 1, 1), dtype=torch.long)
    controller = LearnedGlobalMomentFrame(elements=(1, 6, 8)).double()
    body, axes, center, diagnostics = controller(positions, numbers)
    rotation = rotation_vector_to_matrix(
        torch.tensor((0.2, -0.3, 0.4), dtype=torch.float64)
    )
    translation = torch.tensor((1.3, -0.7, 0.2), dtype=torch.float64)
    transformed = positions @ rotation.mT + translation
    transformed_body, transformed_axes, transformed_center, _ = controller(
        transformed, numbers
    )
    torch.testing.assert_close(transformed_body, body, rtol=2.0e-12, atol=2.0e-12)
    torch.testing.assert_close(
        transformed_axes,
        rotation @ axes,
        rtol=2.0e-12,
        atol=2.0e-12,
    )
    torch.testing.assert_close(
        transformed_center,
        center @ rotation.mT + translation,
        rtol=2.0e-12,
        atol=2.0e-12,
    )
    assert diagnostics["frame_quality"] > 1.0e-3

    objective = (body * torch.randn_like(body)).sum()
    gradients = torch.autograd.grad(
        objective,
        controller.score_head[-1].weight,
        retain_graph=True,
    )
    assert torch.linalg.vector_norm(gradients[0]) > 0

    # Exact force fitting differentiates a coordinate VJP back into the
    # controller parameters.  Keep this mixed derivative qualified so a
    # fused distance primitive without grad-grad support cannot return.
    force_proxy = torch.autograd.grad(
        objective,
        positions,
        create_graph=True,
        retain_graph=True,
    )[0]
    mixed_objective = (force_proxy * torch.randn_like(force_proxy)).sum()
    mixed_gradient = torch.autograd.grad(
        mixed_objective,
        controller.score_head[-1].weight,
    )[0]
    assert torch.isfinite(mixed_gradient).all()
    assert torch.linalg.vector_norm(mixed_gradient) > 0

    batched = torch.stack((positions, positions + 0.01 * torch.randn_like(positions)))
    batch_body, batch_axes, _, _ = controller(batched, numbers)
    for index, row in enumerate(batched):
        serial_body, serial_axes, _, _ = controller(row, numbers)
        torch.testing.assert_close(batch_body[index], serial_body)
        torch.testing.assert_close(batch_axes[index], serial_axes)


def test_quantile_direct_scale_bypasses_radial_node_pooling(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    radial_map = QuantileSpokeRadialMap(
        template,
        residual_log_scale=0.7,
        bins=8,
    )
    generator = torch.Generator().manual_seed(20260803)
    fields = torch.randn(
        2,
        3,
        len(template.offsets),
        dtype=template.offsets.dtype,
        generator=generator,
    )
    direct = torch.randn(
        2,
        len(template.atomic_numbers),
        template.maximum_directions,
        dtype=template.offsets.dtype,
        generator=generator,
    )
    scale, _height, _derivative = radial_map._chart_inputs(
        fields,
        template,
        direct_scale=direct,
    )
    torch.testing.assert_close(scale, 0.7 * direct)

    changed = fields.clone()
    changed[:, 0].mul_(100.0).add_(37.0)
    changed_scale = radial_map._chart_inputs(
        changed,
        template,
        direct_scale=direct,
    )[0]
    torch.testing.assert_close(changed_scale, scale)


def test_quantile_charge_spin_adapter_is_zero_lift_and_batched(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    template = ethanol_element_template
    controller = HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            radial_chart="quantile",
            quantile_bins=8,
            l_max=1,
            feature_widths=(4, 3),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
            enable_isotropic_residual=True,
            state_conditioning="charge-spin",
        ),
        backbone=_StickTestHub(),
    ).double()
    assert controller.state_adapter is not None
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, -0.2, 2.55],
            [1.80, 0.1, -0.66],
            [-1.70, 0.3, -0.72],
        ],
        dtype=torch.float64,
    )

    controller.set_electronic_state(torch.tensor([1.0, 0.0]))
    cation_zero = controller(positions, template)
    controller.set_electronic_state(torch.tensor([-1.0, 0.0]))
    anion_zero = controller(positions, template)
    torch.testing.assert_close(cation_zero[0], anion_zero[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(cation_zero[1], anion_zero[1], rtol=0.0, atol=0.0)
    assert float(cation_zero[2]["state_conditioning_correction_rms"].detach()) == 0.0

    with torch.no_grad():
        controller.state_adapter[..., 0].fill_(0.4)
        controller.state_adapter[..., 1].fill_(-0.2)
    batch = positions.unsqueeze(0).expand(3, -1, -1).clone()
    controller.set_electronic_state(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]))
    coordinates, weights, diagnostics = controller.forward_batch(batch, template)
    assert not torch.allclose(coordinates[0], coordinates[2])
    assert not torch.allclose(weights[0], weights[2])
    assert float(diagnostics["state_conditioning_correction_rms"].detach()) > 0.0

    loss = coordinates.square().sum() + weights.square().sum()
    (adapter_gradient,) = torch.autograd.grad(loss, controller.state_adapter)
    assert bool(torch.isfinite(adapter_gradient).all())
    assert float(adapter_gradient.abs().max()) > 0.0


def test_stick_fractions_ordering_and_gauge_invariance(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    chart = StickBreakingRadialChart(ethanol_element_template)
    first, extent, logits = _stick_inputs(chart)
    radii, weights, diagnostics = chart(first, extent, logits)
    shifted = logits + torch.randn(
        *logits.shape[:-1], 1, generator=torch.Generator().manual_seed(19)
    )
    shifted_radii, shifted_weights, _ = chart(first, extent, shifted)
    torch.testing.assert_close(shifted_radii, radii, rtol=2.0e-13, atol=2.0e-13)
    torch.testing.assert_close(shifted_weights, weights, rtol=3.0e-13, atol=3.0e-13)
    fractions = diagnostics["stick_gap_fractions"]
    active_spoke = chart.direction_valid_mask[None].expand(fractions.shape[0], -1, -1)
    torch.testing.assert_close(
        fractions.sum(dim=-1)[active_spoke],
        torch.ones_like(fractions.sum(dim=-1)[active_spoke]),
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    assert bool((fractions[chart.gap_valid_mask[None].expand_as(fractions)] > 0).all())
    difference = radii[..., 1:] - radii[..., :-1]
    gap_valid = chart.gap_valid_mask[None].expand_as(difference)
    assert bool((difference[gap_valid] > 0.0).all())


def test_stick_head_is_identity_initialized_and_differentiable(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    chart = StickBreakingRadialChart(ethanol_element_template)
    head = StickBreakingRadialHead(chart, 7).double()
    token = torch.randn(1, chart.atoms, chart.directions, 7, requires_grad=True)
    radii, weights, _ = head(token)
    torch.testing.assert_close(radii, chart.reference_radii[None], rtol=2e-14, atol=2e-14)
    loss = radii.square().sum() + weights.square().sum()
    gradient = torch.autograd.grad(loss, token, create_graph=True)[0]
    assert bool(torch.isfinite(gradient).all())


@pytest.mark.parametrize("bins", (4, 6, 8, 12))
def test_rqs_identity_is_exact(bins: int) -> None:
    cdf = MonotoneRQSCDF(bins).double()
    heights = torch.zeros(3, bins)
    derivatives = torch.zeros(3, bins + 1)
    values = torch.linspace(0.0, 1.0, 101).repeat(3, 1)
    forward = cdf(values, heights, derivatives)
    inverse = cdf.inverse(values, heights, derivatives)
    torch.testing.assert_close(forward.value, values, rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(
        forward.derivative,
        torch.ones_like(values),
        rtol=2e-14,
        atol=2e-14,
    )
    torch.testing.assert_close(inverse.value, values, rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(
        inverse.derivative,
        torch.ones_like(values),
        rtol=2e-14,
        atol=2e-14,
    )


@pytest.mark.parametrize("bins", (4, 8, 12))
def test_rqs_inverse_positive_derivative_and_serial_batch_agreement(
    bins: int,
) -> None:
    generator = torch.Generator().manual_seed(90 + bins)
    cdf = MonotoneRQSCDF(bins).double()
    heights = 0.7 * torch.randn(4, bins, generator=generator)
    derivatives = 0.5 * torch.randn(4, bins + 1, generator=generator)
    quantiles = torch.linspace(0.003, 0.997, 79).repeat(4, 1)
    inverse = cdf.inverse(quantiles, heights, derivatives)
    reconstructed = cdf(inverse.value, heights, derivatives)
    torch.testing.assert_close(reconstructed.value, quantiles, rtol=2.0e-11, atol=2.0e-11)
    assert bool((inverse.derivative > 0.0).all())
    for row in range(4):
        serial = cdf.inverse(quantiles[row], heights[row], derivatives[row])
        torch.testing.assert_close(serial.value, inverse.value[row], rtol=2e-13, atol=2e-13)
        torch.testing.assert_close(
            serial.derivative,
            inverse.derivative[row],
            rtol=3e-13,
            atol=3e-13,
        )


def test_rqs_analytic_derivative_matches_finite_difference() -> None:
    bins = 6
    cdf = MonotoneRQSCDF(bins).double()
    generator = torch.Generator().manual_seed(47)
    heights = 0.4 * torch.randn(2, bins, generator=generator)
    derivatives = 0.3 * torch.randn(2, bins + 1, generator=generator)
    values = torch.tensor([[0.071, 0.283, 0.619, 0.911]]).expand(2, -1)
    result = cdf(values, heights, derivatives)
    epsilon = 1.0e-6
    finite = (
        cdf(values + epsilon, heights, derivatives).value
        - cdf(values - epsilon, heights, derivatives).value
    ) / (2.0 * epsilon)
    torch.testing.assert_close(result.derivative, finite, rtol=3e-8, atol=3e-9)


@pytest.mark.parametrize("bins", (4, 6, 8, 12))
def test_quantile_identity_reproduces_parent_m4_rule(
    ethanol_element_template: ConsistentLebedevGridTemplate,
    bins: int,
) -> None:
    template = ethanol_element_template
    chart = RadialImportanceQuantileChart(template, bins=bins)
    scale = torch.zeros(1, chart.atoms, chart.directions)
    heights = torch.zeros(*scale.shape, bins)
    derivatives = torch.zeros(*scale.shape, bins + 1)
    radii, weights, diagnostics = chart(scale, heights, derivatives)
    expected_radii = template.unpack_physical(
        torch.linalg.vector_norm(template.offsets, dim=-1)[None]
    )
    torch.testing.assert_close(radii, expected_radii, rtol=3e-13, atol=3e-13)
    torch.testing.assert_close(
        weights,
        template.structured_parent_weights[None],
        rtol=5e-13,
        atol=5e-13,
    )
    valid = chart.valid_mask[None]
    assert bool((diagnostics["quantile_cdf_derivative"][valid] > 0).all())


def test_quantile_radii_weights_and_dr_du_are_well_formed(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    chart = RadialImportanceQuantileChart(ethanol_element_template, bins=6)
    generator = torch.Generator().manual_seed(4)
    scale = 0.2 * torch.randn(1, chart.atoms, chart.directions, generator=generator)
    heights = 0.5 * torch.randn(*scale.shape, chart.bins, generator=generator)
    derivatives = 0.35 * torch.randn(*scale.shape, chart.bins + 1, generator=generator)
    radii, weights, diagnostics = chart(scale, heights, derivatives)
    difference = radii[..., 1:] - radii[..., :-1]
    gap_valid = (chart.valid_mask[..., 1:] & chart.valid_mask[..., :-1])[None]
    assert bool((difference[gap_valid] > 0.0).all())
    valid = chart.valid_mask[None]
    assert bool((weights[valid] > 0.0).all())
    assert bool(torch.isfinite(diagnostics["quantile_dr_du"][valid]).all())

    quantiles = chart.quantiles[chart.atom_element_indices][None, :, None, :].expand(
        1, chart.atoms, chart.directions, chart.shells
    )
    epsilon = 2.0e-7
    plus, _, _ = chart.evaluate_quantiles(scale, heights, derivatives, quantiles + epsilon)
    minus, _, _ = chart.evaluate_quantiles(scale, heights, derivatives, quantiles - epsilon)
    finite = (plus - minus) / (2.0 * epsilon)
    torch.testing.assert_close(
        diagnostics["quantile_dr_du"][valid],
        finite[valid],
        rtol=2.0e-6,
        atol=2.0e-6,
    )


def test_rqs_parameter_derivatives_pass_gradcheck() -> None:
    bins = 4
    cdf = MonotoneRQSCDF(bins).double()
    quantiles = torch.tensor([[0.08, 0.31, 0.57, 0.89]])
    heights = (0.15 * torch.randn(1, bins)).requires_grad_(True)
    derivatives = (0.12 * torch.randn(1, bins + 1)).requires_grad_(True)

    def function(h: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        result = cdf.inverse(quantiles, h, d)
        return torch.cat((result.value, result.derivative), dim=-1)

    assert torch.autograd.gradcheck(
        function,
        (heights, derivatives),
        eps=1.0e-6,
        atol=3.0e-5,
        rtol=3.0e-4,
    )


def test_quantile_head_is_identity_initialized_and_differentiable(
    ethanol_element_template: ConsistentLebedevGridTemplate,
) -> None:
    chart = RadialImportanceQuantileChart(ethanol_element_template, bins=4)
    head = RadialImportanceQuantileHead(chart, 9).double()
    token = torch.randn(1, chart.atoms, chart.directions, 9, requires_grad=True)
    radii, weights, _ = head(token)
    expected_radii = ethanol_element_template.unpack_physical(
        torch.linalg.vector_norm(ethanol_element_template.offsets, dim=-1)[None]
    )
    torch.testing.assert_close(radii, expected_radii, rtol=3e-13, atol=3e-13)
    gradient = torch.autograd.grad(radii.square().sum() + weights.square().sum(), token)[0]
    assert bool(torch.isfinite(gradient).all())


@pytest.mark.parametrize("kind", ("stick", "quantile"))
def test_chart_geometry_response_matches_directional_finite_difference(
    ethanol_element_template: ConsistentLebedevGridTemplate,
    kind: str,
) -> None:
    """Both chart paths remain conservative under geometry-conditioned logits."""

    template = ethanol_element_template
    stick = StickBreakingRadialChart(template)
    quantile = RadialImportanceQuantileChart(template, bins=4)
    direction_x = template.lebedev_directions[template.atom_element_indices, :, 0][None]
    shell_coordinate = torch.linspace(-0.6, 0.7, template.maximum_shells - 1)[None, None, None]

    def energy(positions: torch.Tensor) -> torch.Tensor:
        atom_scalar = positions.square().sum(dim=-1)
        spoke_scalar = atom_scalar[..., None] * direction_x
        if kind == "stick":
            first = 0.025 * spoke_scalar
            extent = -0.018 * spoke_scalar
            logits = (
                0.04 * spoke_scalar[..., None] * shell_coordinate
                + 0.01 * positions[..., 1, None, None]
            )
            radii, weights, _ = stick(first, extent, logits)
        else:
            scale = 0.02 * spoke_scalar
            height_slot = torch.linspace(-0.5, 0.5, quantile.bins)[None, None, None]
            derivative_slot = torch.linspace(0.4, -0.4, quantile.bins + 1)[None, None, None]
            heights = 0.035 * spoke_scalar[..., None] * height_slot
            derivatives = 0.03 * spoke_scalar[..., None] * derivative_slot
            radii, weights, _ = quantile(scale, heights, derivatives)
        flat_radii = template.pack_structured(radii)
        flat_weights = template.pack_structured(weights)
        coordinates = (
            positions[:, template.parent_atoms]
            + flat_radii[..., None] * template.point_directions[None]
        )
        integrand = 0.03 * coordinates.square().sum(dim=-1) + torch.sin(0.2 * coordinates).sum(
            dim=-1
        )
        return (flat_weights * integrand).sum()

    positions = torch.tensor(
        [
            [
                [0.1, -0.2, 0.05],
                [0.0, 0.1, 2.4],
                [1.7, -0.1, -0.6],
                [-1.6, 0.2, -0.7],
            ]
        ],
        requires_grad=True,
    )
    perturbation = torch.randn(positions.shape, generator=torch.Generator().manual_seed(97))
    perturbation = perturbation / torch.linalg.vector_norm(perturbation)
    analytic = (torch.autograd.grad(energy(positions), positions)[0] * perturbation).sum()
    epsilon = 2.0e-5
    finite = (
        energy((positions.detach() + epsilon * perturbation))
        - energy((positions.detach() - epsilon * perturbation))
    ) / (2.0 * epsilon)
    torch.testing.assert_close(analytic, finite, rtol=2.0e-7, atol=2.0e-7)
