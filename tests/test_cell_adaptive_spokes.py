"""Contracts for cell-adaptive spoke extents."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from model.pbe_operator.cell_adaptive_spokes import (
    CellAdaptiveConfig,
    CellAdaptiveQuantileChart,
    boundary_mu,
    spoke_extent,
)
from model.pbe_operator.radial_grid_charts import RadialImportanceQuantileChart

torch.set_default_dtype(torch.float64)


def test_boundary_mu_solves_the_size_adjusted_condition() -> None:
    a = torch.linspace(-0.5, 0.5, 11)
    for nu in (0.3, 0.7, 0.85):
        mu = boundary_mu(a, nu)
        torch.testing.assert_close(mu + a * (1 - mu.square()), torch.full_like(a, nu), atol=1e-12, rtol=0)
        assert bool((mu.abs() <= 1).all())


def _pair(distance: float = 4.0):
    positions = torch.tensor([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
    adjustment = torch.zeros(2, 2)
    charges = torch.tensor([6, 6])
    return positions, adjustment, charges


def test_extent_is_where_the_cell_product_reaches_epsilon() -> None:
    config = CellAdaptiveConfig(mode="product")
    positions, adjustment, charges = _pair(4.0)
    directions = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]]).expand(2, -1, -1)
    extent = spoke_extent(positions, None, directions, adjustment, charges, config)
    # Toward the neighbour: s(nu) = 1e-6 along the axis, nu = mu = (2r - D) / D.
    nu = torch.tensor(0.0)
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = torch.tensor(mid)
        for _ in range(3):
            f = 0.5 * f * (3 - f * f)
        if 0.5 * (1 - float(f)) > 1e-6:
            lo = mid
        else:
            hi = mid
    expected = 4.0 * (1 + lo) / 2
    assert abs(float(extent[0, 0]) - expected) < 1e-6
    # Perpendicular: mu -> 0 at infinity, never reaches epsilon: the cap.
    assert abs(float(extent[0, 1]) - 11.0) < 1e-9
    assert abs(float(extent[0, 2]) - 11.0) < 1e-9


def test_extent_is_periodic_and_shorter_in_crowded_cells() -> None:
    config = CellAdaptiveConfig(mode="product")
    cell = 7.0 * torch.eye(3)
    positions = torch.tensor([[1.0, 1.0, 1.0], [3.5, 1.2, 0.8]])
    adjustment = torch.zeros(2, 2)
    charges = torch.tensor([6, 6])
    direction = torch.nn.functional.normalize(torch.randn(2, 50, 3, generator=torch.Generator().manual_seed(0)), dim=-1)
    shifted = positions + torch.tensor([7.0, 0.0, -7.0])
    a = spoke_extent(positions, cell, direction, adjustment, charges, config)
    b = spoke_extent(shifted, cell, direction, adjustment, charges, config)
    torch.testing.assert_close(a, b, atol=1e-10, rtol=0)
    # In a 7-bohr periodic box every spoke meets an image well before the cap.
    assert float(a.max()) < 7.0


def test_extent_gradient_matches_finite_difference() -> None:
    config = CellAdaptiveConfig()
    cell = 9.0 * torch.eye(3)
    generator = torch.Generator().manual_seed(1)
    positions = 9.0 * torch.rand(5, 3, generator=generator)
    adjustment = 0.2 * (torch.rand(5, 5, generator=generator) - 0.5)
    charges = torch.tensor([6, 1, 1, 6, 1])
    direction = torch.nn.functional.normalize(torch.randn(5, 20, 3, generator=generator), dim=-1)
    probe = torch.randn(5, 20, generator=generator)
    step = torch.randn(5, 3, generator=generator)

    def energy(p):
        return (probe * spoke_extent(p, cell, direction, adjustment, charges, config)).sum()

    live = positions.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(energy(live), live)
    h = 1e-6
    numeric = (energy(positions + h * step) - energy(positions - h * step)) / (2 * h)
    torch.testing.assert_close((gradient * step).sum(), numeric, atol=1e-7, rtol=1e-6)


def _chart(shells: int = 16, directions: int = 6):
    template = SimpleNamespace(
        offsets=torch.zeros(1, 3),
        elements=(6,),
        maximum_shells=shells,
        element_shell_counts=torch.tensor([shells]),
        atom_element_indices=torch.tensor([0]),
        structured_valid_mask=torch.ones(1, directions, shells, dtype=torch.bool),
        lebedev_weights=torch.full((1, directions), 1.0 / directions),
        structured_parent_weights=torch.ones(1, directions, shells),
    )
    return RadialImportanceQuantileChart(template, bins=8), directions


def test_without_extent_the_chart_is_unchanged() -> None:
    chart, directions = _chart()
    scale = 0.1 * torch.randn(1, 1, directions)
    heights = 0.3 * torch.randn(1, 1, directions, 8)
    derivatives = 0.3 * torch.randn(1, 1, directions, 9)
    radii, weights, _ = chart(scale, heights, derivatives)
    chart.__class__ = CellAdaptiveQuantileChart
    radii2, weights2, _ = chart(scale, heights, derivatives)
    torch.testing.assert_close(radii, radii2, atol=0, rtol=0)
    torch.testing.assert_close(weights, weights2, atol=0, rtol=0)


@pytest.mark.parametrize("extent", [2.0, 3.5, 6.0])
def test_spoke_quadrature_integrates_over_zero_to_extent(extent: float) -> None:
    chart, directions = _chart(shells=40)
    chart.__class__ = CellAdaptiveQuantileChart
    chart.spoke_extent = torch.full((1, 1, directions), extent)
    scale = torch.zeros(1, 1, directions)
    heights = torch.zeros(1, 1, directions, 8)
    derivatives = torch.zeros(1, 1, directions, 9)
    radii, weights, diagnostics = chart(scale, heights, derivatives)
    # Shells lie inside [0, extent] and the radial rule integrates a smooth
    # function over exactly that interval: sum_w f(r) = 4 pi int_0^R f r^2 dr.
    assert float(radii.max()) < extent
    # A partitioned integrand vanishes smoothly at the spoke end.
    f = lambda r: torch.exp(-0.7 * r) * (1 - (r / extent).square()).clamp_min(0).pow(3)
    total = (weights * f(radii)).sum()
    grid = torch.linspace(0, extent, 200001)
    reference = 4 * math.pi * torch.trapezoid(f(grid) * grid.square(), grid)
    assert abs(float(total) / float(reference) - 1) < 1e-6


def test_extent_second_derivative_matches_finite_difference_of_gradient() -> None:
    """Force-loss training needs exact mixed derivatives of the extent."""

    config = CellAdaptiveConfig()
    cell = 9.0 * torch.eye(3)
    generator = torch.Generator().manual_seed(3)
    positions = 9.0 * torch.rand(5, 3, generator=generator)
    adjustment = 0.2 * (torch.rand(5, 5, generator=generator) - 0.5)
    charges = torch.tensor([6, 1, 1, 6, 1])
    direction = torch.nn.functional.normalize(torch.randn(5, 20, 3, generator=generator), dim=-1)
    probe = torch.randn(5, 20, generator=generator)
    u = torch.randn(5, 3, generator=generator)
    v = torch.randn(5, 3, generator=generator)

    def gradient_along_u(p, create_graph):
        live = p.clone().requires_grad_(True)
        energy = (probe * spoke_extent(live, cell, direction, adjustment, charges, config)).sum()
        (grad,) = torch.autograd.grad(energy, live, create_graph=create_graph)
        return (grad * u).sum(), live

    value, live = gradient_along_u(positions, True)
    (hessian_u,) = torch.autograd.grad(value, live)
    h = 1e-5
    plus, _ = gradient_along_u(positions + h * v, False)
    minus, _ = gradient_along_u(positions - h * v, False)
    numeric = (plus - minus) / (2 * h)
    torch.testing.assert_close((hessian_u * v).sum(), numeric, atol=1e-6, rtol=1e-5)



@pytest.mark.parametrize("mode", ["cone", "product"])
def test_both_modes_are_periodic_and_differentiable(mode: str) -> None:
    config = CellAdaptiveConfig(mode=mode)
    cell = 9.0 * torch.eye(3)
    generator = torch.Generator().manual_seed(7)
    positions = 9.0 * torch.rand(5, 3, generator=generator)
    adjustment = 0.2 * (torch.rand(5, 5, generator=generator) - 0.5)
    adjustment = adjustment - adjustment.T
    charges = torch.tensor([6, 1, 1, 6, 1])
    direction = torch.nn.functional.normalize(torch.randn(5, 20, 3, generator=generator), dim=-1)
    a = spoke_extent(positions, cell, direction, adjustment, charges, config)
    b = spoke_extent(positions + torch.tensor([9.0, -9.0, 0.0]), cell, direction, adjustment, charges, config)
    torch.testing.assert_close(a, b, atol=1e-9, rtol=0)
    probe = torch.randn(5, 20, generator=generator)
    step = torch.randn(5, 3, generator=generator)
    live = positions.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad((probe * spoke_extent(live, cell, direction, adjustment, charges,
                                                           config)).sum(), live)
    h = 1e-6
    f = lambda q: (probe * spoke_extent(q, cell, direction, adjustment, charges, config)).sum()
    numeric = (f(positions + h * step) - f(positions - h * step)) / (2 * h)
    torch.testing.assert_close((gradient * step).sum(), numeric, atol=1e-7, rtol=1e-6)


def test_saturation_is_an_exact_radial_change_of_variables() -> None:
    from model.pbe_operator.cell_adaptive_spokes import saturate

    # Gauss-Laguerre-like reference rule on [0, inf) for a decaying integrand,
    # then saturate at L: the new rule integrates the same function over [0, L).
    n = 400
    u = (torch.arange(n) + 0.5) / n
    r = -torch.log1p(-u) * 2.0                     # r in (0, inf)
    w = 2.0 / (1 - u) / n * r.square()             # r^2 dr
    # Partitioned integrands vanish near the saturation length (2.2x the cell
    # boundary); the infinite tail is mapped onto the approach to L.
    f = lambda x: torch.exp(-1.3 * x) * (1 - (x / 3.0).square()).clamp_min(0).pow(3)
    limit = torch.full_like(r, 3.0)
    r2, factor = saturate(r, limit)
    assert float(r2.max()) < 3.0
    total = (w * factor * f(r2)).sum()
    grid = torch.linspace(0, 3.0, 400001)
    reference = torch.trapezoid(f(grid) * grid.square(), grid)
    assert abs(float(total) / float(reference) - 1) < 2e-3


def test_saturation_length_is_periodic_and_differentiable() -> None:
    from model.pbe_operator.cell_adaptive_spokes import saturation_length

    cell = 9.0 * torch.eye(3)
    generator = torch.Generator().manual_seed(9)
    positions = 9.0 * torch.rand(5, 3, generator=generator)
    adjustment = 0.2 * (torch.rand(5, 5, generator=generator) - 0.5)
    adjustment = adjustment - adjustment.T
    direction = torch.nn.functional.normalize(torch.randn(5, 20, 3, generator=generator), dim=-1)
    a = saturation_length(positions, cell, direction, adjustment, margin=2.2)
    b = saturation_length(positions + torch.tensor([9.0, 0.0, -18.0]), cell, direction, adjustment, margin=2.2)
    torch.testing.assert_close(a, b, atol=1e-9, rtol=0)
    probe = torch.randn(5, 20, generator=generator)
    step = torch.randn(5, 3, generator=generator)
    live = positions.clone().requires_grad_(True)
    f = lambda q: (probe * saturation_length(q, cell, direction, adjustment, margin=2.2)).sum()
    (gradient,) = torch.autograd.grad(f(live), live)
    h = 1e-6
    numeric = (f(positions + h * step) - f(positions - h * step)) / (2 * h)
    torch.testing.assert_close((gradient * step).sum(), numeric, atol=1e-7, rtol=1e-6)
