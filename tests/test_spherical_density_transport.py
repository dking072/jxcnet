"""Contracts for the learned spherical-density angular transport."""

from __future__ import annotations

from types import SimpleNamespace

from e3nn import o3
import numpy as np
import pytest
import torch
from torch import nn

from model.pbe_operator.hub_spoke_grid import (
    HubSpokeGridConfig,
    HubSpokeGridController,
)
from model.pbe_operator.spherical_density_transport import (
    SphericalHarmonicField,
    SphericalTransportConfig,
    SphericalTransportHubSpokeGridController,
    _fit_product_map,
    bound_density_coefficients,
    moser_sphere_transport,
    promote_to_spherical_transport,
    sum_of_squares_coefficients,
)

PARAMETRIZATIONS = ("sum-of-squares", "bounded-linear")


def _lebedev(order: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen_grid = pytest.importorskip("pyscf.dft.gen_grid")
    grid = torch.as_tensor(np.asarray(gen_grid.MakeAngularGrid(order)), dtype=torch.float64)
    return grid[:, :3], grid[:, 3] / grid[:, 3].sum()


def _random_coefficients(l_max: int, scale: float, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    count = (l_max + 1) ** 2 - 1
    return scale * torch.randn(count, dtype=torch.float64, generator=generator)


def _density(field: SphericalHarmonicField, coefficients, directions) -> torch.Tensor:
    return 1.0 + (coefficients * field.values(directions)[..., 1:]).sum(dim=-1)


def test_harmonic_gradient_maps_match_autograd() -> None:
    field = SphericalHarmonicField(5)
    points = torch.nn.functional.normalize(torch.randn(40, 3, dtype=torch.float64), dim=-1)
    count = 35
    for index in range(count):
        selector = torch.zeros(count, dtype=torch.float64)
        degree = int(field.degrees[index])
        selector[index] = degree * (degree + 1)  # undo the inverse Laplacian
        mapped = field.potential_gradient_map(selector)
        analytic = torch.einsum("ak,pk->pa", mapped, field.values(points)[:, :25])
        probe = points.clone().requires_grad_(True)
        (reference,) = torch.autograd.grad(field.values(probe)[:, 1 + index].sum(), probe)
        torch.testing.assert_close(analytic, reference, atol=1.0e-11, rtol=1.0e-11)


def test_zero_density_transport_is_the_exact_identity() -> None:
    field = SphericalHarmonicField(4)
    directions, _ = _lebedev(110)
    moved, jacobian = moser_sphere_transport(
        field, directions, torch.zeros(24, dtype=torch.float64), steps=4
    )
    torch.testing.assert_close(moved, directions, atol=1.0e-15, rtol=0.0)
    torch.testing.assert_close(jacobian, torch.ones_like(jacobian), atol=0.0, rtol=0.0)


def test_bounded_density_is_positive_with_guaranteed_margin() -> None:
    field = SphericalHarmonicField(6)
    directions, _ = _lebedev(1202)
    for seed in range(5):
        raw = _random_coefficients(6, 3.0, seed)
        bounded, bound = bound_density_coefficients(raw, field.degrees, 0.9)
        deviation = (_density(field, bounded, directions) - 1.0).abs().max()
        assert float(bound) < 0.9
        assert float(deviation) <= float(bound) + 1.0e-12
    # Identity to first order: the scaling is 1 - u/2 + O(u^2).
    small = 1.0e-4 * _random_coefficients(6, 1.0, 11)
    bounded, _ = bound_density_coefficients(small, field.degrees, 0.9)
    torch.testing.assert_close(bounded, small, atol=0.0, rtol=1.0e-4)


def test_transport_pushes_the_uniform_rule_onto_the_density() -> None:
    """E_uniform[Y_n(T(s))] = integral of Y_n rho / 4 pi = c_n."""

    field = SphericalHarmonicField(4)
    directions, weights = _lebedev(590)
    coefficients, _ = bound_density_coefficients(
        _random_coefficients(4, 0.4, 3), field.degrees, 0.9
    )
    errors = []
    for steps in (2, 4, 8):
        moved, _ = moser_sphere_transport(field, directions, coefficients, steps=steps)
        moments = (weights[:, None] * field.values(moved)[:, 1:]).sum(dim=0)
        errors.append(float((moments - coefficients).abs().max()))
    assert errors[-1] < 2.0e-5 * float(coefficients.abs().max())
    assert errors[-1] < errors[0]


def test_transported_rule_integrates_smooth_functions() -> None:
    """The moved rule is exact for the continuous flow but no longer for a
    polynomial space: its error is the Lebedev error of f(T) / rho(T), which
    must converge with the parent order, with an RK4 floor far below it."""

    field = SphericalHarmonicField(4)
    coefficients, _ = bound_density_coefficients(
        _random_coefficients(4, 0.4, 7), field.degrees, 0.9
    )
    wave = torch.tensor([0.7, -1.1, 0.4], dtype=torch.float64)
    kappa = float(torch.linalg.vector_norm(wave))
    exact = float(np.sinh(kappa) / kappa)  # mean of exp(k.x) over the sphere
    errors = []
    for order in (302, 1202, 5810):
        directions, weights = _lebedev(order)
        moved, jacobian = moser_sphere_transport(field, directions, coefficients, steps=8)
        assert float(jacobian.min()) > 0.0
        errors.append(abs(float((weights * jacobian * torch.exp(moved @ wave)).sum()) - exact))
    assert errors[0] < 1.0e-4
    assert errors[1] < 1.0e-1 * errors[0]
    assert errors[2] < 1.0e-8


def test_inverse_density_matches_the_discrete_map_jacobian() -> None:
    field = SphericalHarmonicField(4)
    coefficients, _ = bound_density_coefficients(
        _random_coefficients(4, 0.4, 5), field.degrees, 0.9
    )
    points = torch.nn.functional.normalize(torch.randn(12, 3, dtype=torch.float64), dim=-1)

    def relative_error(steps: int) -> float:
        def mapping(vector: torch.Tensor) -> torch.Tensor:
            unit = vector / torch.linalg.vector_norm(vector)
            return moser_sphere_transport(field, unit, coefficients, steps=steps)[0]

        worst = 0.0
        for point in points:
            helper = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            if abs(float(point @ helper)) > 0.9:
                helper = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
            first = torch.nn.functional.normalize(torch.linalg.cross(point, helper), dim=0)
            second = torch.linalg.cross(point, first)
            derivative = torch.autograd.functional.jacobian(mapping, point)
            area = torch.linalg.vector_norm(
                torch.linalg.cross(derivative @ first, derivative @ second)
            )
            moved, jacobian = moser_sphere_transport(field, point, coefficients, steps=steps)
            worst = max(worst, float((area / jacobian - 1.0).abs()))
        return worst

    coarse = relative_error(2)
    fine = relative_error(8)
    assert fine < 1.0e-5
    assert fine < coarse


def test_transport_commutes_with_rotations() -> None:
    l_max = 4
    field = SphericalHarmonicField(l_max)
    rotation = o3.rand_matrix(dtype=torch.float64)
    # e3nn's tabulated Wigner matrices are only float32-accurate; identify the
    # exact float64 representation from Y(R x) = D Y(x).
    samples = torch.nn.functional.normalize(torch.randn(200, 3, dtype=torch.float64), dim=-1)
    wigner = torch.linalg.lstsq(
        field.values(samples)[:, 1:], field.values(samples @ rotation.mT)[:, 1:]
    ).solution.mT
    coefficients, _ = bound_density_coefficients(
        _random_coefficients(l_max, 0.4, 9), field.degrees, 0.9
    )
    directions, _ = _lebedev(110)
    moved, jacobian = moser_sphere_transport(field, directions, coefficients, steps=4)
    rotated, rotated_jacobian = moser_sphere_transport(
        field, directions @ rotation.mT, wigner @ coefficients, steps=4
    )
    torch.testing.assert_close(rotated, moved @ rotation.mT, atol=1.0e-10, rtol=0.0)
    torch.testing.assert_close(rotated_jacobian, jacobian, atol=1.0e-10, rtol=0.0)


# Controller-level contracts use the same injected covariant hub pattern as
# ``tests/test_hub_spoke_grid.py``, with a richer direction set so that the
# angular transport has a nontrivial sphere to move.


def _template() -> SimpleNamespace:
    directions, angular = _lebedev(26)
    offsets, weights, parents, blocks, block_atoms, block_shells, sizes = ([] for _ in range(7))
    block = 0
    radii = (0.25, 0.65, 1.3)
    for atom, scale in ((0, 1.0), (1, 0.8)):
        for shell, unscaled in enumerate(radii):
            offsets.append(unscaled * scale * directions)
            weights.append(0.05 * (shell + 1) * angular)
            parents.extend([atom] * len(directions))
            blocks.extend([block] * len(directions))
            block_atoms.append(atom)
            block_shells.append(shell)
            sizes.append(len(directions))
            block += 1
    return SimpleNamespace(
        offsets=torch.cat(offsets),
        raw_weights=torch.cat(weights),
        parent_atoms=torch.tensor(parents),
        point_blocks=torch.tensor(blocks),
        block_atoms=torch.tensor(block_atoms),
        block_shells=torch.tensor(block_shells),
        block_sizes=torch.tensor(sizes, dtype=torch.float64),
        block_shell_fraction=torch.linspace(0.0, 1.0, len(radii), dtype=torch.float64).repeat(2),
        atomic_numbers=torch.tensor([6, 8]),
    )


class _CovariantHub(nn.Module):
    feature_widths = (4, 3, 2)
    l_max = 2
    feature_irreps = o3.Irreps("4x0e + 3x1o + 2x2e")

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def hub_features(self, positions_bohr, atomic_numbers, cell_bohr=None):
        del cell_bohr
        vector = positions_bohr.flip(0) - positions_bohr
        distance = torch.linalg.vector_norm(vector, dim=-1)
        direction = vector / distance[:, None].clamp_min(1.0e-12)
        scalar = torch.stack(
            (torch.ones_like(distance), distance, atomic_numbers.to(distance) / 8.0, distance**2),
            dim=-1,
        )[..., None]
        y1 = o3.spherical_harmonics(1, direction, normalize=True, normalization="component")
        y2 = o3.spherical_harmonics(2, direction, normalize=True, normalization="component")
        return [
            scalar * self.scale,
            torch.stack((y1, distance[:, None] * y1, distance[:, None] ** 2 * y1), dim=1)
            * self.scale,
            torch.stack((y2, distance[:, None] * y2), dim=1) * self.scale,
        ]


def _parent() -> HubSpokeGridController:
    return HubSpokeGridController(
        _template(),
        HubSpokeGridConfig(
            backbone="injected",
            radial_mode="residual",
            l_max=2,
            feature_widths=(4, 3, 2),
            weight_hidden_channels=12,
            slot_embedding_channels=5,
            elements=(1, 6, 8),
        ),
        backbone=_CovariantHub(),
    )


def _promoted(**overrides) -> SphericalTransportHubSpokeGridController:
    config = SphericalTransportConfig(l_max=2, hidden_channels=16, **overrides)
    return promote_to_spherical_transport(_parent(), _template(), config)


def _activate(controller: SphericalTransportHubSpokeGridController, std: float = 2.0) -> None:
    with torch.no_grad():
        for generator in controller.spherical_density_head.generators.values():
            generator[-1].weight.normal_(std=std)
            generator[-1].bias.normal_(std=std)


POSITIONS = torch.tensor([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2]], dtype=torch.float64)


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
@pytest.mark.parametrize("radial_basis", [1, 3])
def test_promotion_reproduces_the_parent_grid_exactly(radial_basis: int, parametrization: str) -> None:
    template = _template()
    parent = _parent()
    with torch.no_grad():
        for generator in parent.head.weight_generators.values():
            generator[-1].weight.normal_(std=0.04)
    expected = parent(POSITIONS, template)
    state = {key: value.clone() for key, value in parent.state_dict().items()}
    promoted = promote_to_spherical_transport(
        parent,
        template,
        SphericalTransportConfig(
            l_max=2, hidden_channels=16, radial_basis=radial_basis, parametrization=parametrization
        ),
    )
    added = set(promoted.state_dict()) - set(state)
    assert added and all(key.startswith("spherical_density_head.") for key in added)
    coordinates, weights, diagnostics = promoted(POSITIONS, template)
    # Radii are re-read from the parent coordinates, so equality is to an ulp.
    torch.testing.assert_close(coordinates, expected[0], atol=1.0e-14, rtol=0.0)
    torch.testing.assert_close(weights, expected[1], atol=0.0, rtol=0.0)
    assert float(diagnostics["maximum_angular_displacement"]) == 0.0
    batch, batch_weights, _ = promoted(POSITIONS[None].repeat(2, 1, 1), template)
    # Batched execution matches the parent's own batch tolerance.
    torch.testing.assert_close(batch[1], expected[0], atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(batch_weights[0], expected[1], atol=1.0e-9, rtol=1.0e-9)


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
@pytest.mark.parametrize("radial_basis", [1, 3])
def test_trained_transport_moves_directions_at_fixed_radius(radial_basis: int, parametrization: str) -> None:
    template = _template()
    promoted = _promoted(radial_basis=radial_basis, parametrization=parametrization)
    parent_coordinates, parent_weights, _ = HubSpokeGridController.forward(
        promoted, POSITIONS, template
    )
    _activate(promoted)
    coordinates, weights, diagnostics = promoted(POSITIONS, template)
    centers = POSITIONS[template.parent_atoms]
    torch.testing.assert_close(
        torch.linalg.vector_norm(coordinates - centers, dim=-1),
        torch.linalg.vector_norm(parent_coordinates - centers, dim=-1),
        atol=1.0e-12,
        rtol=0.0,
    )
    assert float(diagnostics["maximum_angular_displacement"]) > 1.0e-2
    jacobian = diagnostics["angular_jacobian"]
    torch.testing.assert_close(weights, parent_weights * jacobian, atol=0.0, rtol=0.0)
    assert float(jacobian.min()) > 0.0
    if radial_basis == 1:
        # One shared transport per spoke: shells of a spoke stay collinear.
        direction = diagnostics["_transported_point_directions"]
        spokes = promoted._transport_point_to_spoke
        torch.testing.assert_close(
            direction, direction[promoted._transport_spoke_points][spokes], atol=0.0, rtol=0.0
        )


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
@pytest.mark.parametrize("radial_basis", [1, 3])
def test_transported_controller_is_rotation_covariant(radial_basis: int, parametrization: str) -> None:
    template = _template()
    promoted = _promoted(radial_basis=radial_basis, parametrization=parametrization)
    _activate(promoted)
    rotation = o3.rand_matrix(dtype=torch.float64)
    first, first_weights, _ = promoted(POSITIONS, template)
    second, second_weights, _ = promoted(
        POSITIONS @ rotation.mT, template, parent_offsets=template.offsets @ rotation.mT
    )
    torch.testing.assert_close(second, first @ rotation.mT, atol=2.0e-8, rtol=2.0e-8)
    torch.testing.assert_close(second_weights, first_weights, atol=2.0e-8, rtol=2.0e-8)


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
@pytest.mark.parametrize("radial_basis", [1, 3])
def test_transported_batch_matches_independent_geometries(radial_basis: int, parametrization: str) -> None:
    template = _template()
    # Float64 copy: the float32 context MLP (shared with the parent design)
    # otherwise contributes batched-GEMM roundoff amplified by the large
    # test activation.
    promoted = _promoted(radial_basis=radial_basis, parametrization=parametrization)
    _activate(promoted, std=0.5)
    promoted = promoted.double()
    other = POSITIONS + torch.tensor([[0.1, -0.2, 0.05], [-0.3, 0.2, 0.1]], dtype=torch.float64)
    batch, batch_weights, _ = promoted(torch.stack((POSITIONS, other)), template)
    for index, geometry in enumerate((POSITIONS, other)):
        single, single_weights, _ = promoted(geometry, template)
        torch.testing.assert_close(batch[index], single, atol=2.0e-10, rtol=2.0e-10)
        torch.testing.assert_close(batch_weights[index], single_weights, atol=2.0e-10, rtol=2.0e-10)


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
@pytest.mark.parametrize("checkpoint_steps", [False, True])
def test_force_mixed_derivative_reaches_the_density_head(
    checkpoint_steps: bool, parametrization: str
) -> None:
    template = _template()
    promoted = _promoted(
        radial_basis=3, checkpoint_steps=checkpoint_steps, parametrization=parametrization
    )
    _activate(promoted, std=0.5)
    positions = POSITIONS.clone().requires_grad_(True)
    coordinates, weights, _ = promoted(positions, template)
    energy = ((0.07 * coordinates.square().sum(dim=-1) + coordinates[:, 0]) * weights).sum()
    (force,) = torch.autograd.grad(energy, positions, create_graph=True)
    (energy.square() + force.square().sum()).backward()
    last = list(promoted.spherical_density_head.generators)[-1]
    gradient = promoted.spherical_density_head.generators[last][-1].weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert float(gradient.norm()) > 0.0
    assert float(promoted.backbone.scale.grad.abs()) > 0.0


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
def test_transported_force_matches_finite_difference(parametrization: str) -> None:
    template = _template()
    promoted = _promoted(radial_basis=3, parametrization=parametrization)
    _activate(promoted, std=0.5)

    def energy(positions: torch.Tensor) -> torch.Tensor:
        coordinates, weights, _ = promoted(positions, template)
        return ((0.07 * coordinates.square().sum(dim=-1) + 0.3 * coordinates[:, 1]) * weights).sum()

    positions = POSITIONS.clone().requires_grad_(True)
    (analytic,) = torch.autograd.grad(energy(positions), positions)
    direction = torch.nn.functional.normalize(torch.randn_like(POSITIONS).flatten(), dim=0).reshape(
        POSITIONS.shape
    )
    step = 1.0e-5
    with torch.no_grad():
        numeric = (energy(POSITIONS + step * direction) - energy(POSITIONS - step * direction)) / (
            2.0 * step
        )
    torch.testing.assert_close((analytic * direction).sum(), numeric, atol=2.0e-7, rtol=2.0e-5)


def test_checkpoint_records_the_transport_configuration() -> None:
    promoted = _promoted(radial_basis=3)
    payload = promoted.checkpoint()
    assert payload["architecture"].endswith("spherical-density-transport")
    assert payload["spherical_transport_config"]["radial_basis"] == 3
    with pytest.raises(ValueError):
        promote_to_spherical_transport(promoted, _template())


def _random_unit(count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(
        torch.randn(count, 3, dtype=torch.float64, generator=generator), dim=-1
    )


def _sos_density(squares: torch.Tensor, floor: float, points: torch.Tensor) -> torch.Tensor:
    square_l_max = int(round(squares.shape[-1] ** 0.5)) - 1
    values = SphericalHarmonicField(max(1, square_l_max)).values(points)[:, : squares.shape[-1]]
    q = values @ squares.mT  # [points, K]
    return floor + (1.0 - floor) * q.square().sum(-1) / squares.square().sum()


@pytest.mark.parametrize("square_l_max", [1, 2, 3])
def test_sum_of_squares_expansion_is_exact(square_l_max: int) -> None:
    field = SphericalHarmonicField(2 * square_l_max)
    product = _fit_product_map(square_l_max)
    generator = torch.Generator().manual_seed(square_l_max)
    squares = torch.randn(3, (square_l_max + 1) ** 2, dtype=torch.float64, generator=generator)
    coefficients = sum_of_squares_coefficients(squares, product, 0.2)
    points = _random_unit(64, 3)
    expanded = 1.0 + field.values(points)[:, 1:] @ coefficients
    torch.testing.assert_close(expanded, _sos_density(squares, 0.2, points), atol=1.0e-12, rtol=0.0)


def test_sum_of_squares_density_respects_its_floor_and_identity() -> None:
    field = SphericalHarmonicField(4)
    product = _fit_product_map(2)
    points, _ = _lebedev(5810)
    for seed in range(5):
        generator = torch.Generator().manual_seed(seed)
        squares = 50.0 * torch.randn(4, 9, dtype=torch.float64, generator=generator)
        rho = 1.0 + field.values(points)[:, 1:] @ sum_of_squares_coefficients(squares, product, 0.15)
        assert float(rho.min()) >= 0.15 - 1.0e-12
    constant = torch.zeros(4, 9, dtype=torch.float64)
    constant[:, 0] = 0.5
    torch.testing.assert_close(
        sum_of_squares_coefficients(constant, product, 0.15),
        torch.zeros(24, dtype=torch.float64),
        atol=0.0,
        rtol=0.0,
    )


def test_sum_of_squares_reaches_contrast_the_linear_bound_cannot() -> None:
    """Four squares, each the degree-2 zonal kernel peaked at a tetrahedral
    direction.  The bounded-linear density saturates near 2x for this shape
    (methods note, Table 3); the sum of squares reaches about 6x."""

    field = SphericalHarmonicField(4)
    product = _fit_product_map(2)
    lobes = torch.nn.functional.normalize(
        torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float64), dim=-1
    )
    squares = field.values(lobes)[:, :9]
    coefficients = sum_of_squares_coefficients(squares, product, 0.15)
    points, _ = _lebedev(5810)
    rho = 1.0 + field.values(points)[:, 1:] @ coefficients
    assert float(rho.max() / rho.min()) > 5.0
    directions, _ = _lebedev(110)
    moved, jacobian = moser_sphere_transport(field, directions, coefficients, steps=8)
    assert float(jacobian.min()) > 0.0
    fine, _ = moser_sphere_transport(field, directions, coefficients, steps=16)
    assert float(torch.arccos((moved * fine).sum(-1).clamp(-1, 1)).max()) < 1.0e-4


def test_sum_of_squares_coefficients_are_rotation_equivariant() -> None:
    field = SphericalHarmonicField(4)
    product = _fit_product_map(2)
    rotation = o3.rand_matrix(dtype=torch.float64)
    samples = _random_unit(300, 5)
    wigner = torch.linalg.lstsq(
        field.values(samples), field.values(samples @ rotation.mT)
    ).solution.mT
    generator = torch.Generator().manual_seed(9)
    squares = torch.randn(3, 9, dtype=torch.float64, generator=generator)
    rotated = sum_of_squares_coefficients(squares @ wigner[:9, :9].mT, product, 0.15)
    expected = wigner[1:, 1:] @ sum_of_squares_coefficients(squares, product, 0.15)
    torch.testing.assert_close(rotated, expected, atol=1.0e-10, rtol=0.0)


@pytest.mark.parametrize("parametrization", PARAMETRIZATIONS)
def test_step_doubling_audit_estimates_the_discretization_error(parametrization: str) -> None:
    template = _template()
    promoted = _promoted(parametrization=parametrization, radial_basis=3)
    _activate(promoted, std=1.0)
    promoted.set_step_doubling_audit(True)
    _coordinates, _weights, diagnostics = promoted(POSITIONS, template)
    summary = diagnostics["spherical_transport_summary"]
    coarse = float(summary["step_doubling_angle_radians"])
    assert 0.0 < coarse < 1.0e-3
    assert float(summary["step_doubling_weight_relative"]) < 1.0e-3
    # The estimate tracks the true error against a much finer integration.
    finer = _promoted(parametrization=parametrization, radial_basis=3, steps=64)
    finer.spherical_density_head.load_state_dict(promoted.spherical_density_head.state_dict())
    reference = finer(POSITIONS, template)[2]["_transported_point_directions"]
    actual = torch.arccos((reference * diagnostics["_transported_point_directions"]).sum(-1).clamp(-1, 1))
    assert float(actual.max()) <= 2.0 * coarse + 1.0e-12
    assert float(actual.max()) >= 0.5 * coarse
