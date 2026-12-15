"""Contracts for the direct atom-hub-to-grid-spoke decoder."""

from __future__ import annotations

import copy
from types import SimpleNamespace

from e3nn import o3
import pytest
import torch
from torch import nn

from model.pbe_operator.hub_spoke_grid import (
    HubSpokeGridConfig,
    HubSpokeGridController,
    ResolutionAwareAngularMask,
    transfer_hub_spoke_state_dict,
    two_vector_rotation_frame,
)


pytest.importorskip("nequip")


def _template() -> SimpleNamespace:
    return _template_with_shells((0.25, 0.65))


def _template_with_shells(radii: tuple[float, ...]) -> SimpleNamespace:
    directions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=torch.float64,
    )
    offsets = []
    weights = []
    parents = []
    blocks = []
    block_atoms = []
    block_shells = []
    block_sizes = []
    block = 0
    for atom, scale in ((0, 1.0), (1, 0.8)):
        for shell, unscaled_radius in enumerate(radii):
            radius = unscaled_radius * scale
            offsets.append(radius * directions)
            weights.append(torch.full((6,), 0.05 * (shell + 1), dtype=torch.float64))
            parents.extend([atom] * 6)
            blocks.extend([block] * 6)
            block_atoms.append(atom)
            block_shells.append(shell)
            block_sizes.append(6)
            block += 1
    return SimpleNamespace(
        offsets=torch.cat(offsets),
        raw_weights=torch.cat(weights),
        parent_atoms=torch.tensor(parents),
        point_blocks=torch.tensor(blocks),
        block_atoms=torch.tensor(block_atoms),
        block_shells=torch.tensor(block_shells),
        block_sizes=torch.tensor(block_sizes, dtype=torch.float64),
        block_shell_fraction=torch.cat(
            (
                torch.linspace(0.0, 1.0, len(radii), dtype=torch.float64),
                torch.linspace(0.0, 1.0, len(radii), dtype=torch.float64),
            )
        ),
        atomic_numbers=torch.tensor([6, 8]),
    )


class _CovariantDummyHub(nn.Module):
    feature_widths = (4, 3, 2)
    l_max = 2
    feature_irreps = o3.Irreps("4x0e + 3x1o + 2x2e")

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        vector = positions_bohr.flip(0) - positions_bohr
        distance = torch.linalg.vector_norm(vector, dim=-1)
        direction = vector / distance[:, None].clamp_min(1.0e-12)
        scalar = torch.stack(
            (
                torch.ones_like(distance),
                distance,
                atomic_numbers.to(distance) / 8.0,
                distance.square(),
            ),
            dim=-1,
        )[..., None]
        y1 = o3.spherical_harmonics(1, direction, normalize=True, normalization="component")
        y2 = o3.spherical_harmonics(2, direction, normalize=True, normalization="component")
        return [
            scalar * self.scale,
            torch.stack(
                (
                    y1,
                    distance[:, None] * y1,
                    distance.square()[:, None] * y1,
                ),
                dim=1,
            )
            * self.scale,
            torch.stack((y2, distance[:, None] * y2), dim=1) * self.scale,
        ]


def _controller(
    mode: str,
    *,
    direct: bool = False,
    tie_direct: bool = False,
    frame_rotation: bool = False,
    frame_id_references: torch.Tensor | None = None,
    protected_core_shells: tuple[int, ...] = (0, 0, 0),
    residual: bool = False,
    reweight: bool = False,
    direct_reweight: bool = False,
    conditioned_direct_reweight: bool = False,
) -> HubSpokeGridController:
    template = _template()
    return HubSpokeGridController(
        template,
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode=mode,
            l_max=2,
            feature_widths=(4, 3, 2),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            direct_spokes=direct,
            tie_direct_spoke_evaluations=tie_direct,
            enable_frame_id_embedding=frame_id_references is not None,
            elements=(1, 6, 8),
            enable_frame_rotation=frame_rotation,
            protected_core_shells=protected_core_shells,
            xc_reweight_mode=(
                "bounded"
                if reweight or direct_reweight or conditioned_direct_reweight
                else "none"
            ),
            direct_xc_reweights=(
                direct_reweight or conditioned_direct_reweight
            ),
            condition_direct_xc_reweights=conditioned_direct_reweight,
            residual_energy_mode=("grid_pooled" if residual else "none"),
            residual_down_channels=3,
            residual_radial_channels=4,
            residual_point_channels=5,
            residual_l_max=2,
            residual_message_layers=1,
            residual_hidden_channels=8,
        ),
        backbone=_CovariantDummyHub(),
        frame_id_reference_positions=frame_id_references,
    )


@pytest.mark.parametrize("mode", ["residual", "absolute"])
def test_hub_spoke_identity_is_exact(mode: str) -> None:
    template = _template()
    controller = _controller(mode)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)
    coordinates, weights, diagnostics = controller(positions, template)
    torch.testing.assert_close(
        coordinates,
        positions[template.parent_atoms] + template.offsets,
        atol=2.0e-10,
        rtol=0.0,
    )
    torch.testing.assert_close(weights, template.raw_weights, atol=2.0e-10, rtol=0.0)
    torch.testing.assert_close(
        diagnostics["radial_jacobian"],
        torch.ones_like(weights),
        atol=2.0e-10,
        rtol=0.0,
    )


@pytest.mark.parametrize("mode", ["residual", "absolute"])
def test_hub_spoke_batch_matches_independent_geometries(mode: str) -> None:
    template = _template()
    controller = _controller(mode)
    first = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)
    second = torch.tensor([[0.1, -0.2, 0.3], [2.0, 0.7, -0.1]], dtype=torch.float64)
    positions = torch.stack((first, second)).requires_grad_(True)
    coordinates, weights, diagnostics = controller(positions, template)
    independent = [controller(value, template) for value in positions.unbind()]
    torch.testing.assert_close(
        coordinates,
        torch.stack([value[0] for value in independent]),
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    torch.testing.assert_close(
        weights,
        torch.stack([value[1] for value in independent]),
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    torch.testing.assert_close(
        diagnostics["radial_jacobian"],
        torch.stack([value[2]["radial_jacobian"] for value in independent]),
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    batched_gradient = torch.autograd.grad(
        coordinates.square().sum() + weights.square().sum(),
        positions,
    )[0]
    reference_gradients = []
    for value in (first, second):
        current = value.detach().clone().requires_grad_(True)
        current_coordinates, current_weights, _ = controller(current, template)
        reference_gradients.append(
            torch.autograd.grad(
                current_coordinates.square().sum() + current_weights.square().sum(),
                current,
            )[0]
        )
    torch.testing.assert_close(
        batched_gradient,
        torch.stack(reference_gradients),
        atol=2.0e-9,
        rtol=2.0e-9,
    )


def test_hub_grid_residual_is_an_exact_grid_preserving_lift() -> None:
    template = _template()
    source = _controller("residual")
    lifted = _controller("residual", residual=True)
    incompatible = lifted.load_state_dict(source.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(
        name.startswith("residual_energy_head.")
        for name in incompatible.missing_keys
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    source_coordinates, source_weights, _ = source(positions, template)
    coordinates, weights, diagnostics = lifted(positions, template)
    torch.testing.assert_close(coordinates, source_coordinates)
    torch.testing.assert_close(weights, source_weights)
    torch.testing.assert_close(
        diagnostics["geometry_residual_energy"],
        torch.zeros_like(diagnostics["geometry_residual_energy"]),
    )

    assert lifted.residual_energy_head is not None
    with torch.no_grad():
        lifted.residual_energy_head.energy_head.weight.fill_(0.1)
    updated_coordinates, updated_weights, updated = lifted(
        positions,
        template,
    )
    torch.testing.assert_close(updated_coordinates, source_coordinates)
    torch.testing.assert_close(updated_weights, source_weights)
    assert float(updated["geometry_residual_energy"].abs()) > 0.0
    force = -torch.autograd.grad(
        updated["geometry_residual_energy"],
        positions,
    )[0]
    assert bool(torch.isfinite(force).all())
    torch.testing.assert_close(
        force.sum(dim=0),
        torch.zeros(3, dtype=force.dtype),
        atol=2.0e-7,
        rtol=0.0,
    )


def test_hub_grid_residual_batch_matches_independent_energies() -> None:
    template = _template()
    controller = _controller("residual", residual=True)
    assert controller.residual_energy_head is not None
    with torch.no_grad():
        controller.residual_energy_head.energy_head.weight.fill_(0.05)
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
            [[0.1, -0.2, 0.3], [2.0, 0.7, -0.1]],
        ],
        dtype=torch.float64,
    )
    _, _, diagnostics = controller(positions, template)
    independent = [
        controller(value, template)[2]["geometry_residual_energy"]
        for value in positions
    ]
    torch.testing.assert_close(
        diagnostics["geometry_residual_energy"],
        torch.stack(independent),
        atol=2.0e-8,
        rtol=2.0e-7,
    )


def test_hub_grid_residual_messages_use_periodic_minimum_image() -> None:
    template = _template()
    controller = _controller("residual", residual=True)
    head = controller.residual_energy_head
    assert head is not None
    with torch.no_grad():
        head.energy_head.weight.fill_(0.05)
    positions = torch.tensor(
        [[[0.2, 0.1, 0.3], [3.8, 0.4, 0.2]]], dtype=torch.float64
    )
    wrapped = positions.clone()
    wrapped[:, 1, 0] -= 4.0
    cell = torch.diag(torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64))
    torch.manual_seed(23)
    features = [
        torch.randn(1, 2, width, 2 * degree + 1)
        for degree, width in enumerate(controller.backbone.feature_widths)
    ]
    radii = torch.linalg.vector_norm(template.offsets, dim=-1)[None]
    weights = template.raw_weights[None]
    directions = template.offsets[None] / radii[..., None]

    energy, _ = head(
        features,
        radii,
        weights,
        directions,
        positions,
        template.parent_atoms,
        template.atomic_numbers,
        cell=cell,
    )
    wrapped_energy, _ = head(
        features,
        radii,
        weights,
        directions,
        wrapped,
        template.parent_atoms,
        template.atomic_numbers,
        cell=cell,
    )
    torch.testing.assert_close(energy, wrapped_energy, atol=2.0e-8, rtol=2.0e-7)


def test_hub_xc_measure_head_is_an_exact_grid_preserving_lift() -> None:
    template = _template()
    source = _controller("residual")
    lifted = _controller("residual", reweight=True)
    incompatible = lifted.load_state_dict(source.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(
        name.startswith("measure_head.")
        for name in incompatible.missing_keys
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )
    source_coordinates, source_weights, _ = source(positions, template)
    coordinates, weights, diagnostics = lifted(positions, template)
    torch.testing.assert_close(coordinates, source_coordinates)
    torch.testing.assert_close(weights, source_weights)
    torch.testing.assert_close(
        diagnostics["raw_atomic_measure_multiplier"],
        torch.ones_like(
            diagnostics["raw_atomic_measure_multiplier"]
        ),
    )
    assert lifted.measure_head is not None
    with torch.no_grad():
        lifted.measure_head.readout.weight.fill_(0.1)
    updated_coordinates, updated_weights, updated = lifted(
        positions,
        template,
    )
    torch.testing.assert_close(updated_coordinates, source_coordinates)
    torch.testing.assert_close(updated_weights, source_weights)
    assert bool(
        (
            updated["raw_atomic_measure_multiplier"] - 1.0
        ).abs().max()
        > 0.0
    )


def test_direct_hub_xc_weights_are_positive_identity_oracle() -> None:
    template = _template()
    controller = _controller("residual", direct_reweight=True)
    assert controller.measure_head is None
    assert controller.direct_xc_reweight_logits is not None
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )
    coordinates, weights, diagnostics = controller(positions, template)
    torch.testing.assert_close(
        coordinates,
        positions[template.parent_atoms] + template.offsets,
        atol=2.0e-10,
        rtol=0.0,
    )
    torch.testing.assert_close(weights, template.raw_weights)
    torch.testing.assert_close(
        diagnostics["raw_atomic_measure_multiplier"],
        torch.ones_like(diagnostics["raw_atomic_measure_multiplier"]),
    )
    with torch.no_grad():
        controller.direct_xc_reweight_logits.copy_(
            torch.linspace(-20.0, 20.0, len(template.offsets))
        )
    _, _, updated = controller(positions, template)
    multiplier = updated["raw_atomic_measure_multiplier"]
    assert float(multiplier.min()) >= controller.config.minimum_xc_reweight
    assert float(multiplier.max()) <= controller.config.maximum_xc_reweight
    assert float(multiplier.max() - multiplier.min()) > 1.0


def test_direct_hub_xc_weight_batch_matches_independent_values() -> None:
    template = _template()
    controller = _controller("residual", direct_reweight=True)
    assert controller.direct_xc_reweight_logits is not None
    with torch.no_grad():
        controller.direct_xc_reweight_logits.normal_(std=0.2)
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
            [[0.1, -0.2, 0.3], [2.0, 0.7, -0.1]],
        ],
        dtype=torch.float64,
    )
    _, _, batched = controller(positions, template)
    independent = [
        controller(value, template)[2]["raw_atomic_measure_multiplier"]
        for value in positions
    ]
    torch.testing.assert_close(
        batched["raw_atomic_measure_multiplier"],
        torch.stack(independent),
    )


def test_conditioned_direct_hub_xc_weights_lift_a_shared_table_exactly() -> None:
    template = _template()
    shared = _controller("residual", direct_reweight=True)
    conditioned = _controller(
        "residual",
        conditioned_direct_reweight=True,
    )
    assert conditioned.measure_head is not None
    with torch.no_grad():
        shared.direct_xc_reweight_logits.normal_(std=0.2)
    incompatible = conditioned.load_state_dict(
        shared.state_dict(),
        strict=False,
    )
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(
        name.startswith("measure_head.")
        for name in incompatible.missing_keys
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    shared_multiplier = shared(
        positions,
        template,
    )[2]["raw_atomic_measure_multiplier"]
    conditioned_multiplier = conditioned(
        positions,
        template,
    )[2]["raw_atomic_measure_multiplier"]
    torch.testing.assert_close(conditioned_multiplier, shared_multiplier)

    with torch.no_grad():
        conditioned.measure_head.readout.weight.normal_(std=0.05)
    changed = conditioned(
        positions,
        template,
    )[2]["raw_atomic_measure_multiplier"]
    assert float((changed - shared_multiplier).abs().max()) > 0.0
    geometry_gradient = torch.autograd.grad(
        changed.square().sum(),
        positions,
    )[0]
    assert float(geometry_gradient.norm()) > 0.0


def test_hub_spoke_state_transfers_to_denser_radial_parent() -> None:
    source_template = _template_with_shells((0.25, 0.65))
    target_template = _template_with_shells((0.20, 0.45, 0.75))
    config = HubSpokeGridConfig(
        backbone="injected",
        radial_mode="residual",
        l_max=2,
        feature_widths=(4, 3, 2),
        weight_hidden_channels=12,
        slot_embedding_channels=5,
        elements=(1, 6, 8),
        enable_isotropic_residual=True,
    )
    source = HubSpokeGridController(
        source_template,
        config,
        backbone=_CovariantDummyHub(),
    )
    target = HubSpokeGridController(
        target_template,
        config,
        backbone=_CovariantDummyHub(),
    )
    with torch.no_grad():
        source.backbone.scale.fill_(1.7)
        source.head.slot_embedding.zero_()
        source.head.slot_embedding[:, 0] = torch.arange(5, dtype=torch.float32)
        source.head.slot_embedding[:, 1] = 2.0 * torch.arange(
            5, dtype=torch.float32
        )
        source.head.isotropic_head[-1].bias.fill_(0.25)

    report = transfer_hub_spoke_state_dict(source.state_dict(), target)
    assert report.source_slot_counts == (0, 2, 2)
    assert report.target_slot_counts == (0, 3, 3)
    torch.testing.assert_close(
        target.head.slot_embedding[1, 1],
        1.5 * torch.arange(5, dtype=torch.float32),
    )
    torch.testing.assert_close(
        target.backbone.scale,
        torch.tensor(1.7),
    )
    assert len(target.radial_map.reference_point_radius) == len(
        target_template.offsets
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )
    coordinates, weights, diagnostics = target(positions, target_template)
    assert coordinates.shape == target_template.offsets.shape
    assert weights.shape == target_template.raw_weights.shape
    assert bool(torch.isfinite(diagnostics["radial_jacobian"]).all())


def test_hub_spoke_transfer_interpolates_all_quantile_head_slots() -> None:
    source_template = _template_with_shells((0.25, 0.65))
    target_template = _template_with_shells((0.20, 0.45, 0.75))
    config = HubSpokeGridConfig(
        backbone="injected",
        radial_mode="residual",
        l_max=2,
        feature_widths=(4, 3, 2),
        weight_hidden_channels=12,
        slot_embedding_channels=5,
        elements=(1, 6, 8),
        enable_isotropic_residual=True,
    )
    source = HubSpokeGridController(
        source_template, config, backbone=_CovariantDummyHub()
    )
    target = HubSpokeGridController(
        target_template, config, backbone=_CovariantDummyHub()
    )
    source.quantile_height_head = copy.deepcopy(source.head)
    source.quantile_derivative_head = copy.deepcopy(source.head)
    target.quantile_height_head = copy.deepcopy(target.head)
    target.quantile_derivative_head = copy.deepcopy(target.head)
    factors = {
        "head": 1.0,
        "quantile_height_head": 2.0,
        "quantile_derivative_head": 3.0,
    }
    with torch.no_grad():
        for name, factor in factors.items():
            head = getattr(source, name)
            head.slot_embedding.zero_()
            head.slot_embedding[:, 0] = factor * torch.arange(5)
            head.slot_embedding[:, 1] = factor * 2.0 * torch.arange(5)
    report = transfer_hub_spoke_state_dict(source.state_dict(), target)
    for name, factor in factors.items():
        torch.testing.assert_close(
            getattr(target, name).slot_embedding[1, 1],
            factor
            * 1.5
            * torch.arange(
                5,
                dtype=getattr(target, name).slot_embedding.dtype,
            ),
        )
        assert f"{name}.slot_embedding" in report.interpolated_parameters


def test_resolution_mask_is_conservative() -> None:
    mask = ResolutionAwareAngularMask(torch.tensor([6, 14, 26, 50]), l_max=8)
    assert mask.allowed_l.tolist() == [3, 5, 7, 8]
    values = mask(torch.arange(4))
    assert values.shape == (4, 9)
    assert not bool(values[0, 4])
    assert bool(values[-1, 8])


def test_two_vector_frame_is_right_handed_covariant_and_differentiable() -> None:
    first = torch.tensor(
        [[0.7, -0.2, 0.4], [0.1, 0.8, -0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    second = torch.tensor(
        [[-0.1, 0.9, 0.2], [0.6, -0.2, 0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    frame, diagnostics = two_vector_rotation_frame(first, second)
    identity = torch.eye(3, dtype=torch.float64).expand(2, -1, -1)
    torch.testing.assert_close(
        frame.mT @ frame,
        identity,
        atol=3.0e-14,
        rtol=0.0,
    )
    torch.testing.assert_close(
        torch.linalg.det(frame),
        torch.ones(2, dtype=torch.float64),
        atol=3.0e-14,
        rtol=0.0,
    )
    assert bool((diagnostics["frame_quality"] > 0.5).all())

    rotation = o3.rand_matrix(dtype=torch.float64)
    rotated, _ = two_vector_rotation_frame(
        first @ rotation.mT,
        second @ rotation.mT,
    )
    torch.testing.assert_close(
        rotated,
        torch.einsum("ij,bjk->bik", rotation, frame),
        atol=3.0e-13,
        rtol=3.0e-13,
    )
    loss = (frame * torch.arange(1, 10, dtype=frame.dtype).reshape(3, 3)).sum()
    gradients = torch.autograd.grad(loss, (first, second))
    assert all(bool(torch.isfinite(value).all()) for value in gradients)


def test_two_vector_frame_preserves_lebedev_point_set_under_reflection() -> None:
    from pyscf.dft import LebedevGrid

    first = torch.tensor([[0.9, -0.2, 0.4]], dtype=torch.float64)
    second = torch.tensor([[0.1, 0.7, -0.3]], dtype=torch.float64)
    reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    frame, _ = two_vector_rotation_frame(first, second)
    reflected_frame, _ = two_vector_rotation_frame(
        first @ reflection.mT,
        second @ reflection.mT,
    )
    lebedev = torch.as_tensor(
        LebedevGrid.MakeAngularGrid(26)[:, :3],
        dtype=torch.float64,
    )
    expected = (lebedev @ frame[0].mT) @ reflection.mT
    actual = lebedev @ reflected_frame[0].mT

    def unordered_rows(value: torch.Tensor) -> set[tuple[float, float, float]]:
        return {
            tuple(float(component) for component in row)
            for row in torch.round(value * 1.0e12) / 1.0e12
        }

    assert unordered_rows(actual) == unordered_rows(expected)


def test_direct_two_vector_rotation_moves_complete_spheres_only() -> None:
    template = _template()
    controller = _controller(
        "residual",
        direct=True,
        frame_rotation=True,
    )
    assert controller.direct_frame_vectors is not None
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )
    rotation = o3.rand_matrix(dtype=torch.float64)
    with torch.no_grad():
        controller.direct_frame_vectors[:, 0] = rotation[:, 0].to(
            controller.direct_frame_vectors
        )
        controller.direct_frame_vectors[:, 1] = rotation[:, 1].to(
            controller.direct_frame_vectors
        )
    coordinates, weights, diagnostics = controller(positions, template)
    expected = (
        positions[template.parent_atoms]
        + template.offsets @ rotation.mT
    )
    torch.testing.assert_close(
        coordinates,
        expected,
        atol=5.0e-8,
        rtol=5.0e-8,
    )
    torch.testing.assert_close(
        weights,
        template.raw_weights,
        atol=2.0e-10,
        rtol=0.0,
    )
    assert float(diagnostics["frame_orthogonality_error"].max()) < 1.0e-12
    assert float(diagnostics["frame_determinant"].min()) > 1.0 - 1.0e-12


def test_protected_core_shells_remove_anisotropic_spoke_outputs() -> None:
    template = _template()
    controller = _controller(
        "residual",
        protected_core_shells=(0, 2, 2),
    )
    with torch.no_grad():
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=0.04)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )
    _coordinates, _weights, diagnostics = controller(positions, template)
    torch.testing.assert_close(
        diagnostics["spoke_outputs_by_l"][1:],
        torch.zeros_like(diagnostics["spoke_outputs_by_l"][1:]),
    )


def test_direct_oracle_projects_protected_shells_to_isotropic_increments() -> None:
    controller = _controller(
        "residual",
        direct=True,
        protected_core_shells=(0, 1, 1),
    )
    assert controller.direct_spoke_field is not None
    with torch.no_grad():
        controller.direct_spoke_field.copy_(
            torch.linspace(
                -0.4,
                0.5,
                len(controller.direct_spoke_field),
                dtype=controller.direct_spoke_field.dtype,
            )
        )
    projected = controller._project_direct_spoke_field()
    blocks = controller.radial_map.evaluation_blocks
    protected_blocks = ~controller.head.anisotropic_block_mask
    for block in torch.nonzero(protected_blocks).flatten():
        selected = projected[blocks == block]
        torch.testing.assert_close(
            selected,
            selected.mean().expand_as(selected),
        )
    assert not torch.equal(projected, controller.direct_spoke_field)


def test_direct_oracle_can_tie_repeated_radial_field_evaluations() -> None:
    controller = _controller(
        "residual",
        direct=True,
        tie_direct=True,
    )
    assert controller.direct_spoke_field is not None
    assert controller.direct_spoke_tie_count < len(
        controller.direct_spoke_field
    )
    with torch.no_grad():
        controller.direct_spoke_field.copy_(
            torch.linspace(
                -0.4,
                0.5,
                len(controller.direct_spoke_field),
                dtype=controller.direct_spoke_field.dtype,
            )
        )
    projected = controller._project_direct_spoke_field()
    labels = controller._direct_spoke_tie_labels
    for label in labels.unique():
        selected = projected[labels == label]
        torch.testing.assert_close(
            selected,
            selected.mean().expand_as(selected),
        )


def test_frame_id_embedding_conditions_single_and_batched_features() -> None:
    references = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    controller = _controller(
        "residual",
        frame_id_references=references,
    )
    numbers = _template().atomic_numbers
    with torch.no_grad():
        controller.frame_id_embeddings[0][1].fill_(0.25)
        controller.frame_id_embeddings[1][1].fill_(0.5)

    first = controller.backbone.hub_features(references[0], numbers)
    first_conditioned, first_id = controller._condition_frame_features(
        first,
        references[0],
    )
    assert int(first_id) == 0
    for original, conditioned in zip(first, first_conditioned, strict=True):
        torch.testing.assert_close(conditioned, original)

    rows = [
        controller.backbone.hub_features(value, numbers)
        for value in references
    ]
    batched = [
        torch.stack([row[degree] for row in rows])
        for degree in range(len(rows[0]))
    ]
    conditioned, frame_ids = controller._condition_frame_features(
        batched,
        references,
    )
    torch.testing.assert_close(frame_ids, torch.tensor([0, 1]))
    torch.testing.assert_close(conditioned[0][0], batched[0][0])
    torch.testing.assert_close(
        conditioned[0][1],
        batched[0][1] + 0.25,
    )
    torch.testing.assert_close(conditioned[1][0], batched[1][0])
    torch.testing.assert_close(
        conditioned[1][1],
        1.5 * batched[1][1],
    )


def test_hub_spoke_radii_remain_ordered() -> None:
    template = _template()
    controller = _controller("absolute")
    with torch.no_grad():
        controller.radial_map.base_preincrement.normal_(mean=-0.5, std=1.5)
        controller.head.isotropic_head[-1].weight.normal_(std=0.05)
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=0.05)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)
    coordinates, weights, _ = controller(positions, template)
    radius = torch.linalg.vector_norm(coordinates - positions[template.parent_atoms], dim=-1)
    assert bool((weights > 0.0).all())
    for atom in range(2):
        points = torch.nonzero(template.parent_atoms == atom).flatten()
        local = radius[points].reshape(2, 6)
        assert bool((local[1] > local[0]).all())


def test_hub_spoke_rotation_covariance() -> None:
    template = _template()
    controller = _controller("residual")
    with torch.no_grad():
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=0.04)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)
    rotation = o3.rand_matrix(dtype=torch.float64)
    first, first_weights, _ = controller(positions, template)
    second, second_weights, _ = controller(
        positions @ rotation.mT,
        template,
        parent_offsets=template.offsets @ rotation.mT,
    )
    torch.testing.assert_close(second, first @ rotation.mT, atol=2.0e-8, rtol=2.0e-8)
    torch.testing.assert_close(second_weights, first_weights, atol=2.0e-8, rtol=2.0e-8)


def test_hub_spoke_sector_mask_is_exact_and_nonpersistent() -> None:
    template = _template()
    controller = _controller("residual")
    with torch.no_grad():
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=0.04)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)
    controller.set_degree_mask((1,))
    _coordinates, _weights, diagnostics = controller(positions, template)
    by_l = diagnostics["spoke_outputs_by_l"]
    assert float(by_l[1].square().sum()) > 0.0
    torch.testing.assert_close(by_l[0], torch.zeros_like(by_l[0]))
    torch.testing.assert_close(by_l[2], torch.zeros_like(by_l[2]))
    assert "head.degree_mask" not in controller.state_dict()

    controller.set_degree_mask(None)
    _coordinates, _weights, restored = controller(positions, template)
    assert float(restored["spoke_outputs_by_l"][2].square().sum()) > 0.0


def test_force_mixed_derivative_reaches_tp_head_and_backbone() -> None:
    template = _template()
    controller = _controller("residual")
    with torch.no_grad():
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=1.0e-2)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    coordinates, weights, _ = controller(positions, template)
    energy = ((0.07 * coordinates.square().sum(dim=-1) + coordinates[:, 0]) * weights).sum()
    (gradient,) = torch.autograd.grad(energy, positions, create_graph=True)
    (energy.square() + gradient.square().sum()).backward()
    head_gradient = controller.head.weight_generators["2"][-1].weight.grad
    backbone_gradient = controller.backbone.scale.grad
    assert head_gradient is not None
    assert backbone_gradient is not None
    assert float(head_gradient.norm()) > 0.0
    assert float(backbone_gradient.abs()) > 0.0


def test_hub_spoke_mixed_and_full64_force_gradients_align() -> None:
    template = _template()
    mixed = _controller("residual")
    with torch.no_grad():
        mixed.backbone.scale.fill_(0.85)
        mixed.head.isotropic_head[-1].weight.normal_(std=1.0e-2)
        for generator in mixed.head.weight_generators.values():
            generator[-1].weight.normal_(std=1.0e-2)
    full = copy.deepcopy(mixed).double()

    def gradient_vector(controller: HubSpokeGridController) -> torch.Tensor:
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
            dtype=torch.float64,
            requires_grad=True,
        )
        coordinates, weights, _ = controller(positions, template)
        assert coordinates.dtype == torch.float64
        assert weights.dtype == torch.float64
        point_value = (
            0.07 * coordinates.square().sum(dim=-1)
            + 0.11 * coordinates[:, 0]
            - 0.03 * coordinates[:, 1]
        )
        energy = torch.sum(point_value * weights, dtype=torch.float64)
        (force,) = torch.autograd.grad(energy, positions, create_graph=True)
        loss = torch.mean(force.square(), dtype=torch.float64)
        parameters = tuple(
            parameter for parameter in controller.parameters() if parameter.requires_grad
        )
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        return torch.cat(
            tuple(
                (torch.zeros_like(parameter) if gradient is None else gradient)
                .detach()
                .double()
                .flatten()
                for parameter, gradient in zip(parameters, gradients, strict=True)
            )
        )

    mixed_gradient = gradient_vector(mixed)
    full_gradient = gradient_vector(full)
    cosine = torch.nn.functional.cosine_similarity(mixed_gradient, full_gradient, dim=0)
    relative = torch.linalg.vector_norm(mixed_gradient - full_gradient) / torch.linalg.vector_norm(
        full_gradient
    ).clamp_min(1.0e-18)
    assert float(cosine) > 0.999
    assert float(relative) < 5.0e-3


def test_hub_spoke_coordinate_force_matches_finite_difference() -> None:
    template = _template()
    controller = _controller("residual")
    with torch.no_grad():
        for generator in controller.head.weight_generators.values():
            generator[-1].weight.normal_(std=1.0e-2)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )

    def energy(value: torch.Tensor) -> torch.Tensor:
        coordinates, weights, _ = controller(value, template)
        point_value = (
            0.07 * coordinates.square().sum(dim=-1)
            + 0.11 * coordinates[:, 0]
            - 0.03 * coordinates[:, 1]
        )
        return (point_value * weights).sum()

    analytic = torch.autograd.grad(energy(positions), positions)[0][1, 0]
    step = 1.0e-5
    plus = positions.detach().clone()
    minus = positions.detach().clone()
    plus[1, 0] += step
    minus[1, 0] -= step
    finite_difference = (energy(plus) - energy(minus)) / (2.0 * step)
    torch.testing.assert_close(
        analytic,
        finite_difference,
        atol=2.0e-7,
        rtol=2.0e-5,
    )


def test_direct_spoke_parameter_gradient_matches_finite_difference() -> None:
    template = _template()
    controller = _controller("residual", direct=True)
    assert controller.direct_spoke_field is not None
    with torch.no_grad():
        controller.direct_spoke_field.normal_(std=2.0e-2)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
    )

    def objective() -> torch.Tensor:
        coordinates, weights, _ = controller(positions, template)
        return ((coordinates.square().sum(dim=-1) + 0.2 * coordinates[:, 2]) * weights).sum()

    objective().backward()
    row = int(controller.radial_map.own_rows[7])
    analytic = controller.direct_spoke_field.grad[row].detach().double().clone()
    # The controller parameter is intentionally FP32.  Use a perturbation
    # that is resolved in its native dtype while evaluating the physical
    # objective in FP64.
    step = 2.0e-3
    with torch.no_grad():
        controller.direct_spoke_field[row] += step
        plus = objective().detach().clone()
        controller.direct_spoke_field[row] -= 2.0 * step
        minus = objective().detach().clone()
        controller.direct_spoke_field[row] += step
    finite_difference = (plus - minus) / (2.0 * step)
    torch.testing.assert_close(
        analytic,
        finite_difference,
        atol=2.0e-7,
        rtol=5.0e-4,
    )


def test_direct_spoke_oracle_bypasses_shared_map() -> None:
    template = _template()
    controller = _controller("residual", direct=True)
    trainable = {
        name for name, parameter in controller.named_parameters() if parameter.requires_grad
    }
    assert trainable == {"direct_spoke_field"}
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    coordinates, weights, _ = controller(positions, template)
    energy = (coordinates.square().sum(dim=-1) * weights).sum()
    (force,) = torch.autograd.grad(energy, positions, create_graph=True)
    (energy.square() + force.square().sum()).backward()
    assert controller.direct_spoke_field is not None
    assert controller.direct_spoke_field.grad is not None
    assert float(controller.direct_spoke_field.grad.norm()) > 0.0


def test_legacy_single_resolution_embedding_folds_into_bias() -> None:
    source = _controller("residual")
    legacy = copy.deepcopy(source.state_dict())
    embedding = torch.tensor([[0.2, -0.3, 0.5]], dtype=torch.float32)
    legacy["head.resolution_embedding.weight"] = embedding
    offset = source.head.feature_widths[0] + source.head.slot_embedding_channels
    expected: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    layer_names = ["isotropic_head.0"] + [
        f"weight_generators.{degree}.0"
        for degree in range(1, source.head.l_max + 1)
    ]
    generator = torch.Generator().manual_seed(20260803)
    for layer_name in layer_names:
        weight_key = f"head.{layer_name}.weight"
        bias_key = f"head.{layer_name}.bias"
        weight = legacy[weight_key]
        resolution_columns = torch.randn(
            len(weight), 3, dtype=weight.dtype, generator=generator
        )
        legacy[weight_key] = torch.cat(
            (
                weight[:, :offset],
                resolution_columns,
                weight[:, offset:],
            ),
            dim=1,
        )
        expected[layer_name] = (
            weight,
            legacy[bias_key] + resolution_columns @ embedding[0],
        )

    target = _controller("residual")
    target.load_state_dict(legacy, strict=True)
    assert not any(
        "resolution_embedding" in name for name in target.state_dict()
    )
    loaded = target.state_dict()
    for layer_name, (weight, bias) in expected.items():
        torch.testing.assert_close(loaded[f"head.{layer_name}.weight"], weight)
        torch.testing.assert_close(loaded[f"head.{layer_name}.bias"], bias)
