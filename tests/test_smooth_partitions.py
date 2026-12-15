"""Contracts for the alternative smooth periodic partitions."""

from __future__ import annotations

import pytest
import torch

from model.pbe_operator.periodic_smooth_becke import smooth_periodic_becke
from model.pbe_operator.smooth_partitions import (
    CompactTapers,
    ExponentialProfiles,
    GridDensityProfiles,
    _m4,
    _m4_prime,
    _m4_second,
    install_partition_policy,
    m4_inverse,
    smooth_periodic_partition,
)

INNER, OUTER, SKIN = 6.0, 8.0, 0.5
POLICIES = ("becke-k1", "becke-k2", "becke-k3", "stockholder-exp", "stockholder-grid",
            "stockholder-grid-matched", "becke-k3-compact")
TAPERS = CompactTapers({8: (5.5, 7.0), 1: (3.5, 4.5)})


def _system(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    cell = 9.5 * torch.eye(3, dtype=torch.float64)
    oxygens = torch.tensor([[1.0, 1.2, 0.9], [4.6, 5.1, 4.4], [7.9, 2.0, 6.3]], dtype=torch.float64)
    bonds = torch.tensor([[1.43, 1.1, 0.0], [-0.36, 1.75, 0.0]], dtype=torch.float64)
    centers = []
    numbers = []
    for oxygen in oxygens:
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=generator))
        centers += [oxygen, oxygen + bonds[0] @ rotation.T, oxygen + bonds[1] @ rotation.T]
        numbers += [8, 1, 1]
    centers = torch.stack(centers)
    numbers = torch.tensor(numbers)
    a_matrix = torch.zeros(len(numbers), len(numbers), dtype=torch.float64)
    for i, zi in enumerate(numbers.tolist()):
        for j, zj in enumerate(numbers.tolist()):
            if zi != zj:
                chi = 0.60 / 0.35 if zi == 8 else 0.35 / 0.60
                u = (chi - 1.0) / (chi + 1.0)
                a_matrix[i, j] = max(-0.5, min(0.5, u / (u * u - 1.0)))
    return cell, centers, numbers, a_matrix


def _profiles(a_matrix, numbers):
    oxygen = int((numbers == 8).nonzero()[0])
    hydrogen = int((numbers == 1).nonzero()[0])
    return ExponentialProfiles.matched_to_becke(0.6, float(a_matrix[oxygen, hydrogen]))


def _points(centers, count: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    parent = torch.randint(0, len(centers), (count,), generator=generator)
    offset = 2.5 * torch.randn(count, 3, dtype=torch.float64, generator=generator)
    return centers[parent] + offset, parent


GRID_PROFILES = GridDensityProfiles.from_rule([1, 8], {1: 8, 8: 16}, {1: 50, 8: 110})


def _weights(policy, points, centers, parent, cell, a_matrix, numbers, profiles, custom_mixed=False):
    if policy == "stockholder-grid":
        profiles = GRID_PROFILES
    if policy == "becke-k3-compact":
        profiles = TAPERS
    if policy == "stockholder-grid-matched":
        oxygen = int((numbers == 8).nonzero()[0])
        hydrogen = int((numbers == 1).nonzero()[0])
        profiles = GRID_PROFILES.matched_to_becke(8, float(a_matrix[oxygen, hydrogen]))
    return smooth_periodic_partition(points, centers, parent, cell, a_matrix, policy=policy, numbers=numbers,
                                     profiles=profiles, inner=INNER, outer=OUTER, skin=SKIN,
                                     point_tile=17, custom_mixed=custom_mixed)[0]


def test_becke_k3_reproduces_the_accepted_partition() -> None:
    cell, centers, numbers, a_matrix = _system()
    points, parent = _points(centers, 64, 1)
    reference = smooth_periodic_becke(points, centers, parent, cell, a_matrix, inner=INNER, outer=OUTER,
                                      skin=SKIN, point_tile=17, custom_mixed=False)[0]
    ours = _weights("becke-k3", points, centers, parent, cell, a_matrix, numbers, None)
    torch.testing.assert_close(ours, reference, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_partition_of_unity(policy: str) -> None:
    """Unity holds over every atom image: p(x, image n of A) equals the
    primary-image weight of A at the lattice-shifted point x - n L."""

    import itertools

    cell, centers, numbers, a_matrix = _system()
    profiles = _profiles(a_matrix, numbers)
    points, _parent = _points(centers, 24, 2)
    total = torch.zeros(len(points), dtype=torch.float64)
    for shift in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        shifted = points - torch.tensor(shift, dtype=torch.float64) @ cell
        for atom in range(len(centers)):
            parent = torch.full((len(points),), atom)
            total += _weights(policy, shifted, centers, parent, cell, a_matrix, numbers, profiles)
    torch.testing.assert_close(total, torch.ones_like(total), atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_weights_are_continuous_as_images_cross_the_switch(policy: str) -> None:
    cell, centers, numbers, a_matrix = _system()
    profiles = _profiles(a_matrix, numbers)
    points, parent = _points(centers, 32, 3)
    # Slide one oxygen so that many images cross the outer radius.
    values = []
    for shift in torch.linspace(0.0, 2.0, 81, dtype=torch.float64):
        moved = centers.clone()
        moved[0, 0] += shift
        values.append(_weights(policy, points, moved, parent, cell, a_matrix, numbers, profiles))
    values = torch.stack(values)
    jumps = (values[1:] - values[:-1]).abs().max()
    curvature = (values[2:] - 2 * values[1:-1] + values[:-2]).abs().max()
    assert float(jumps) < 0.05
    assert float(curvature) < 5e-3


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("custom_mixed", [False, True])
def test_center_gradient_matches_finite_difference(policy: str, custom_mixed: bool) -> None:
    cell, centers, numbers, a_matrix = _system()
    profiles = _profiles(a_matrix, numbers)
    points, parent = _points(centers, 24, 4)
    probe = torch.randn(len(points), dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    direction = torch.randn_like(centers)

    def energy(c):
        return (probe * _weights(policy, points, c, parent, cell, a_matrix, numbers, profiles,
                                 custom_mixed=custom_mixed)).sum()

    live = centers.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(energy(live), live)
    step = 1e-6
    numeric = (energy(centers + step * direction) - energy(centers - step * direction)) / (2 * step)
    torch.testing.assert_close((gradient * direction).sum(), numeric, atol=1e-8, rtol=1e-6)


def test_stockholder_is_smoother_than_becke_along_a_bond_bisector() -> None:
    """Across the O...H hydrogen-bond direction the stockholder transition
    is wider than the k=3 Becke transition."""

    cell, centers, numbers, a_matrix = _system()
    profiles = _profiles(a_matrix, numbers)
    oxygen, hydrogen = centers[0], centers[4]  # oxygen of water 0, hydrogen of water 1
    t = torch.linspace(0.05, 0.95, 181, dtype=torch.float64)[:, None]
    line = oxygen + t * (hydrogen - oxygen)
    parent = torch.zeros(len(line), dtype=torch.long)

    def width(policy):
        values = _weights(policy, line, centers, parent, cell, a_matrix, numbers, profiles)
        return float((values[1:] - values[:-1]).abs().max())

    assert width("stockholder-exp") < width("becke-k3")
    assert width("becke-k1") < width("becke-k3")


def test_install_routes_only_the_selected_policy() -> None:
    import model.pbe_operator.periodic_xc_grid as physics

    cell, centers, numbers, a_matrix = _system()
    profiles = _profiles(a_matrix, numbers)
    points, parent = _points(centers, 16, 6)

    class Dummy:
        becke_partition_policy = "smooth-radius-v1"

    dummy = Dummy()
    try:
        install_partition_policy(dummy, "stockholder-exp", numbers=numbers, profiles=profiles)
        assert dummy.becke_partition_policy == "stockholder-exp"
        routed, _ = physics.periodic_becke_parent_weights(
            points, centers, parent, cell, a_matrix, partition_policy="stockholder-exp",
            smooth_inner_bohr=INNER, smooth_outer_bohr=OUTER, smooth_skin_bohr=SKIN)
        expected = _weights("stockholder-exp", points, centers, parent, cell, a_matrix, numbers, profiles)
        torch.testing.assert_close(routed, expected, atol=1e-15, rtol=0.0)
        forwarded, _ = physics.periodic_becke_parent_weights(
            points, centers, parent, cell, a_matrix, partition_policy="smooth-radius-v1",
            smooth_inner_bohr=INNER, smooth_outer_bohr=OUTER, smooth_skin_bohr=SKIN)
        reference = smooth_periodic_becke(points, centers, parent, cell, a_matrix, inner=INNER,
                                          outer=OUTER, skin=SKIN)[0]
        torch.testing.assert_close(forwarded, reference, atol=1e-15, rtol=0.0)
    finally:
        physics.periodic_becke_parent_weights = physics._original_periodic_becke_parent_weights
        physics.periodic_becke_parent_weights_batch = physics._original_periodic_becke_parent_weights_batch
        physics._partition_routes = {}


def test_m4_inverse_has_exact_first_and_second_derivatives() -> None:
    y = torch.tensor([1e-6, 1e-3, 0.05, 0.3, 0.7, 0.95, 0.999], dtype=torch.float64)
    t = _m4(y).clone().requires_grad_(True)
    root = m4_inverse(t)
    torch.testing.assert_close(root, y, atol=1e-13, rtol=1e-11)
    (first,) = torch.autograd.grad(root.sum(), t, create_graph=True)
    torch.testing.assert_close(first, 1.0 / _m4_prime(y), rtol=1e-10, atol=0.0)
    (second,) = torch.autograd.grad(first.sum(), t)
    torch.testing.assert_close(second, -_m4_second(y) / _m4_prime(y).pow(3), rtol=1e-8, atol=0.0)


def test_grid_density_integrates_to_the_point_count() -> None:
    profiles = GridDensityProfiles.from_rule([8], {8: 16}, {8: 110})
    r = torch.logspace(-16, 1.6, 400001, dtype=torch.float64)
    density = profiles.log_profile(r, torch.full_like(r, 8, dtype=torch.long)).exp()
    total = torch.trapezoid(density * 4 * torch.pi * r.square() * r, torch.log(r))
    assert abs(float(total) - 110 * 17) / (110 * 17) < 2e-3


def test_balance_heuristic_gives_each_atom_its_own_core() -> None:
    cell, centers, numbers, a_matrix = _system()
    for atom in range(len(centers)):
        point = centers[atom][None] + torch.tensor([[1e-3, 0.0, 0.0]], dtype=torch.float64)
        weight = _weights("stockholder-grid", point, centers, torch.tensor([atom]), cell, a_matrix,
                          numbers, None)
        assert float(weight) > 0.999


def test_matched_balance_heuristic_places_the_bond_boundary_like_becke() -> None:
    cell, centers, numbers, a_matrix = _system()
    oxygen, hydrogen = centers[0], centers[1]
    t = torch.linspace(0.05, 0.95, 901, dtype=torch.float64)[:, None]
    line = oxygen + t * (hydrogen - oxygen)
    parent = torch.zeros(len(line), dtype=torch.long)
    becke = _weights("becke-k3", line, centers, parent, cell, a_matrix, numbers, None)
    matched = _weights("stockholder-grid-matched", line, centers, parent, cell, a_matrix, numbers, None)
    crossing = lambda w: float(t[int(torch.argmin((w - 0.5).abs()))])
    # Same intramolecular O-H boundary to within a few hundredths of the bond.
    assert abs(crossing(becke) - crossing(matched)) < 0.08


def test_compact_becke_vanishes_beyond_each_elements_outer_radius() -> None:
    cell, centers, numbers, a_matrix = _system()
    points, parent = _points(centers, 400, 11)
    weights = _weights("becke-k3-compact", points, centers, parent, cell, a_matrix, numbers, None)
    delta = points - centers[parent]
    delta = delta - torch.round(delta @ torch.linalg.inv(cell)) @ cell
    distance = torch.linalg.vector_norm(delta, dim=-1)
    outer = torch.where(numbers[parent] == 8, 7.0, 4.5).to(distance)
    beyond = distance >= outer
    assert int(beyond.sum()) > 20
    assert float(weights[beyond].abs().max()) == 0.0
    # Inside every taper the compact weight is the plain Becke k3 weight.
    plain = _weights("becke-k3", points, centers, parent, cell, a_matrix, numbers, None)
    assert float((weights - plain).abs().max()) > 1e-3   # tapers do act somewhere


def test_compact_becke_rejects_uncovered_points() -> None:
    cell, centers, numbers, a_matrix = _system()
    points, parent = _points(centers, 64, 12)
    tight = CompactTapers({8: (0.5, 1.0), 1: (0.3, 0.6)})
    with pytest.raises(ValueError, match="untapered core"):
        smooth_periodic_partition(points, centers, parent, cell, a_matrix, policy="becke-k3-compact",
                                  numbers=numbers, profiles=tight, inner=INNER, outer=OUTER, skin=SKIN,
                                  point_tile=17, custom_mixed=False)
