import numpy as np
import torch


def test_width_bucketed_periodic_plan_retains_density_first_jet(monkeypatch):
    """The numerical AO payload lives in leaves when widths differ."""

    from model.nao.periodic_grid_poisson import (
        _padded_periodic_plan_from_coo,
    )
    from model.pbe_operator.periodic_xc_grid import (
        _density_first_jet_from_padded_plan,
    )

    monkeypatch.setenv("NAO_LOCAL_AO_WIDTH_QUANTUM", "1")
    generator = torch.Generator().manual_seed(822)
    point = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    ao = torch.tensor([0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3])
    value = torch.randn(
        len(point), dtype=torch.float64, generator=generator, requires_grad=True
    )
    ao_gradient = torch.randn(
        len(point), 3, dtype=torch.float64, generator=generator,
        requires_grad=True,
    )
    raw_density = torch.randn(
        4, 4, dtype=torch.float64, generator=generator, requires_grad=True
    )
    density = 0.5 * (raw_density + raw_density.T)
    plan = _padded_periodic_plan_from_coo(
        point=point,
        ao=ao,
        value=value,
        gradient=ao_gradient,
        point_count=4,
        nao=4,
        batch_size=2,
    )
    assert len(plan.density_buckets) == 2

    actual_rho, actual_gradient = _density_first_jet_from_padded_plan(
        density, plan
    )
    dense_ao = value.new_zeros(4, 4).index_put(
        (point, ao), value, accumulate=True
    )
    dense_gradient = ao_gradient.new_zeros(4, 3, 4)
    for axis in range(3):
        dense_gradient[:, axis, :] = ao_gradient.new_zeros(4, 4).index_put(
            (point, ao), ao_gradient[:, axis], accumulate=True
        )
    expected_rho = torch.einsum("pi,ij,pj->p", dense_ao, density, dense_ao)
    expected_gradient = 2.0 * torch.einsum(
        "pxi,ij,pj->px", dense_gradient, density, dense_ao
    )
    torch.testing.assert_close(actual_rho, expected_rho)
    torch.testing.assert_close(actual_gradient, expected_gradient)

    actual_bars = torch.autograd.grad(
        actual_rho.square().sum() + actual_gradient.square().sum(),
        (raw_density, value, ao_gradient),
        retain_graph=True,
    )
    expected_bars = torch.autograd.grad(
        expected_rho.square().sum() + expected_gradient.square().sum(),
        (raw_density, value, ao_gradient),
    )
    for actual, expected in zip(actual_bars, expected_bars, strict=True):
        torch.testing.assert_close(actual, expected)


def test_grid_slot_alignment_reorders_complete_spokes_without_changing_gradients():
    from model.pbe_operator.periodic_xc_grid import (
        _grid_slot_alignment_order,
    )

    # Two atoms, four directions, and two radial shells.  Current labels are
    # changed independently within each atom, as happens under the accepted
    # cubic-frame quotient.
    point_index = torch.arange(16).reshape(2, 4, 2)
    reference_spokes = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    reference = reference_spokes.repeat_interleave(2, dim=0).repeat(2, 1)
    permutation = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]])
    current = reference.clone()
    for atom in range(2):
        current[point_index[atom].reshape(-1)] = reference_spokes[
            permutation[atom]
        ].repeat_interleave(2, dim=0)
    order, minimum = _grid_slot_alignment_order(
        point_index, reference, current
    )
    assert order is not None
    torch.testing.assert_close(minimum, torch.tensor(1.0, dtype=minimum.dtype))
    torch.testing.assert_close(current.index_select(0, order), reference)

    values = torch.randn(16, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(16, dtype=torch.float64, requires_grad=True)
    original = (values * weights).sum()
    aligned = (
        values.index_select(0, order) * weights.index_select(0, order)
    ).sum()
    original_gradient = torch.autograd.grad(original, (values, weights), retain_graph=True)
    aligned_gradient = torch.autograd.grad(aligned, (values, weights))
    torch.testing.assert_close(aligned, original)
    for actual, expected in zip(aligned_gradient, original_gradient, strict=True):
        torch.testing.assert_close(actual, expected)


def test_periodic_prepared_density_first_jet_can_feed_xc_without_recontraction():
    from types import SimpleNamespace

    from model.pbe_operator.periodic_xc_grid import (
        PeriodicAtomicXCGridFunctional,
    )

    generator = torch.Generator().manual_seed(519)
    ao = torch.randn(2, 7, 4, dtype=torch.float64, generator=generator)
    ao_gradient = torch.randn(
        2, 7, 3, 4, dtype=torch.float64, generator=generator
    )
    coefficients = torch.randn(2, 4, 2, dtype=torch.float64, generator=generator)
    density = coefficients @ coefficients.mT
    prepared = SimpleNamespace(
        ao=ao,
        ao_gradient=ao_gradient,
        grid_weights=torch.rand(2, 7, dtype=torch.float64, generator=generator),
    )
    rho, gradient = (
        PeriodicAtomicXCGridFunctional.density_and_gradient_from_prepared_batch(
            density, prepared
        )
    )
    split = PeriodicAtomicXCGridFunctional.energy_from_density_gradient_batch(
        rho, gradient, prepared
    )
    direct = PeriodicAtomicXCGridFunctional.energy_from_prepared_batch(
        density, prepared
    )
    torch.testing.assert_close(split, direct, atol=0.0, rtol=0.0)

    live_density = density.detach().requires_grad_(True)
    authority_energy = PeriodicAtomicXCGridFunctional.energy_from_prepared_batch(
        live_density, prepared
    )
    (authority_fock,) = torch.autograd.grad(authority_energy.sum(), live_density)
    rho, gradient = (
        PeriodicAtomicXCGridFunctional.density_and_gradient_from_prepared_batch(
            live_density.detach(), prepared
        )
    )
    _energy, rho_bar, gradient_bar = (
        PeriodicAtomicXCGridFunctional.energy_point_adjoints_from_density_gradient_batch(
            rho, gradient, prepared
        )
    )
    candidate_fock = PeriodicAtomicXCGridFunctional.fock_from_point_adjoints_batch(
        rho_bar, gradient_bar, prepared
    )
    authority_fock = 0.5 * (
        authority_fock + authority_fock.transpose(1, 2)
    )
    torch.testing.assert_close(
        candidate_fock, authority_fock, atol=2.0e-12, rtol=2.0e-12
    )


def test_periodic_atomic_grouped_xc_matches_independent_density_traversals():
    from types import SimpleNamespace

    from pyscf.pbc import gto
    from torch import nn

    from model.pbe_operator.periodic_xc_grid import (
        PeriodicAtomicXCGridFunctional,
    )
    from model.grids.ao import extract_basis
    from model.grids.atom_grid import bragg_a_matrix

    dtype = torch.float64
    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 9.0
    cell.atom = [("H", (2.0, 2.5, 3.0)), ("H", (3.4, 2.5, 3.0))]
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.spin = 0
    cell.verbose = 0
    cell.build()
    basis = extract_basis(cell, dtype=dtype)
    parent = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    offsets = torch.tensor(
        [
            [0.31, 0.07, -0.11],
            [-0.18, 0.29, 0.09],
            [0.05, -0.16, 0.34],
            [0.27, -0.08, 0.15],
            [-0.22, 0.25, -0.06],
            [0.11, 0.04, -0.28],
        ],
        dtype=dtype,
    )

    class FixedController(nn.Module):
        def forward(self, positions, template, *, cell=None):
            coordinates = positions.index_select(0, template.parent_atoms) + template.offsets
            weights = positions.new_full((len(coordinates),), 0.7)
            return coordinates, weights, {}

    template = SimpleNamespace(
        basis=basis,
        offsets=offsets,
        parent_atoms=parent,
        a_matrix=bragg_a_matrix(torch.tensor([1, 1]), dtype=dtype),
    )
    functional = PeriodicAtomicXCGridFunctional(
        template,
        FixedController(),
        torch.tensor(cell.lattice_vectors(), dtype=dtype),
        compact_relative_amplitude=1.0e-12,
        compact_maximum_radius=20.0,
        coordinate_tile_points=3,
        contraction_tile_points=3,
        becke_candidates=4,
        becke_candidate_block=2,
        becke_point_tile=3,
    )
    generator = torch.Generator().manual_seed(8120)
    raw = torch.randn(2, basis.nao, basis.nao, dtype=dtype, generator=generator)
    densities = (0.5 * (raw + raw.mT)).requires_grad_(True)
    positions = torch.tensor(cell.atom_coords(), dtype=dtype).requires_grad_(True)
    grouped = functional.energies(densities, positions)
    grouped_bars = torch.autograd.grad(grouped.sum(), (densities, positions))

    reference_densities = densities.detach().clone().requires_grad_(True)
    reference_positions = positions.detach().clone().requires_grad_(True)
    independent = torch.stack(
        [functional.energy(row, reference_positions) for row in reference_densities]
    )
    independent_bars = torch.autograd.grad(
        independent.sum(), (reference_densities, reference_positions)
    )
    torch.testing.assert_close(grouped, independent, atol=3.0e-12, rtol=3.0e-12)
    for actual, expected in zip(grouped_bars, independent_bars, strict=True):
        torch.testing.assert_close(actual, expected, atol=3.0e-10, rtol=3.0e-10)


def test_periodic_batched_block_ao_backend_matches_independent_tiles():
    from types import SimpleNamespace

    from pyscf.pbc import gto
    from torch import nn

    from model.pbe_operator.periodic_xc_grid import (
        PeriodicAtomicXCGridFunctional,
    )
    from model.grids.ao import extract_basis
    from model.grids.atom_grid import bragg_a_matrix

    dtype = torch.float64
    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 8.0
    cell.atom = [("H", (2.0, 2.5, 3.0)), ("H", (3.4, 2.5, 3.0))]
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.spin = 0
    cell.verbose = 0
    cell.build()
    basis = extract_basis(cell, dtype=dtype)
    parent = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    offsets = torch.tensor(
        [
            [0.31, 0.07, -0.11],
            [-0.18, 0.29, 0.09],
            [0.05, -0.16, 0.34],
            [0.27, -0.08, 0.15],
            [-0.22, 0.25, -0.06],
            [0.11, 0.04, -0.28],
        ],
        dtype=dtype,
    )

    class FixedController(nn.Module):
        def forward_batch(self, positions, template, *, cell=None):
            coordinates = (
                positions.index_select(1, template.parent_atoms)
                + template.offsets[None]
            )
            weights = positions.new_full(coordinates.shape[:2], 0.7)
            return coordinates, weights, {}

    template = SimpleNamespace(
        basis=basis,
        offsets=offsets,
        parent_atoms=parent,
        a_matrix=bragg_a_matrix(torch.tensor([1, 1]), dtype=dtype),
    )
    functional = PeriodicAtomicXCGridFunctional(
        template,
        FixedController(),
        torch.tensor(cell.lattice_vectors(), dtype=dtype),
        compact_relative_amplitude=1.0e-12,
        compact_maximum_radius=20.0,
        coordinate_tile_points=3,
        contraction_tile_points=3,
        becke_candidates=4,
        becke_candidate_block=2,
        becke_point_tile=3,
    )
    positions = torch.tensor(cell.atom_coords(), dtype=dtype)[None]
    direction = torch.tensor(
        [[[0.2, -0.1, 0.3], [-0.4, 0.25, 0.15]]], dtype=dtype
    )

    def evaluate(backend):
        live = positions.detach().clone().requires_grad_(True)
        functional.periodic_ao_backend = backend
        prepared = functional.prepare_learned_hartree_batch(live)
        scalar = prepared.ao.square().sum() + prepared.ao_gradient.square().sum()
        (gradient,) = torch.autograd.grad(scalar, live, create_graph=True)
        (directional_second,) = torch.autograd.grad(
            torch.sum(gradient * direction), live
        )
        return (
            prepared.ao.detach(),
            prepared.ao_gradient.detach(),
            gradient.detach(),
            directional_second.detach(),
        )

    authority = evaluate("blocks")
    candidate = evaluate("batched-blocks")
    for actual, expected in zip(candidate, authority, strict=True):
        torch.testing.assert_close(actual, expected, atol=3.0e-12, rtol=3.0e-12)

    # The persistent padded-local inference boundary must honor a requested
    # contraction tile below its qualified 32-point production cap.  This is
    # what bounds the active-AO union for replicated cells.
    functional.periodic_ao_backend = "padded-local"
    prepared = functional.prepare_learned_hartree_batch(
        positions.detach().clone().requires_grad_(True)
    )
    assert prepared.local_grid is not None
    assert prepared.local_grid.batch_size == 3

    # A force-boundary transport replay does not consume quadrature weights:
    # the functional reverse has already accounted for their geometry
    # derivative.  Skipping Becke construction must therefore leave the
    # density first jet and its complete coordinate VJP unchanged.
    generator = torch.Generator().manual_seed(9281)
    raw_density = torch.randn(
        1, basis.nao, basis.nao, dtype=dtype, generator=generator
    )
    density = 0.5 * (raw_density + raw_density.mT)
    density_bar = torch.randn(1, len(parent), dtype=dtype, generator=generator)
    gradient_bar = torch.randn(
        1, len(parent), 3, dtype=dtype, generator=generator
    )

    def transport_replay(transport_only):
        live = positions.detach().clone().requires_grad_(True)
        replay = functional.prepare_learned_hartree_batch(
            live, transport_only=transport_only
        )
        rho, rho_gradient = functional.density_and_gradient_from_prepared_batch(
            density, replay
        )
        scalar = torch.sum(rho * density_bar) + torch.sum(
            rho_gradient * gradient_bar
        )
        (position_bar,) = torch.autograd.grad(scalar, live)
        return rho.detach(), rho_gradient.detach(), position_bar.detach()

    full_transport = transport_replay(False)
    partition_free_transport = transport_replay(True)
    for actual, expected in zip(
        partition_free_transport, full_transport, strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=3.0e-11, rtol=3.0e-11)

    point_density = 0.1 + torch.rand(
        1, len(parent), dtype=dtype, generator=generator
    )
    point_gradient = torch.randn(
        1, len(parent), 3, dtype=dtype, generator=generator
    )

    def functional_replay(functional_only):
        live = positions.detach().clone().requires_grad_(True)
        replay = functional.prepare_learned_hartree_batch(
            live, functional_only=functional_only
        )
        energy = functional.energy_from_density_gradient_batch(
            point_density, point_gradient, replay
        ).sum()
        (position_bar,) = torch.autograd.grad(energy, live)
        return energy.detach(), position_bar.detach()

    full_functional = functional_replay(False)
    geometry_only_functional = functional_replay(True)
    for actual, expected in zip(
        geometry_only_functional, full_functional, strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=3.0e-11, rtol=3.0e-11)


def _becke_fixture(dtype=torch.float64):
    from model.grids.atom_grid import bragg_a_matrix

    centers = torch.tensor(
        [[1.1, 2.0, 2.5], [3.0, 2.2, 2.4], [2.0, 3.8, 2.7]],
        dtype=dtype,
    )
    numbers = torch.tensor([8, 1, 1])
    parent = torch.tensor([0, 0, 1, 1, 2, 2])
    offsets = torch.tensor(
        [[0.2, 0.1, 0.0], [-0.3, 0.2, 0.1], [0.1, -0.2, 0.0],
         [0.2, 0.3, -0.1], [-0.1, 0.2, 0.2], [0.3, -0.1, 0.1]],
        dtype=dtype,
    )
    points = centers.index_select(0, parent) + offsets
    return points, centers, parent, bragg_a_matrix(numbers, dtype=dtype)


def test_periodic_becke_recovers_global_operator_in_large_cell():
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
    )
    from model.grids.becke import becke_partition_weights

    points, centers, parent, a_matrix = _becke_fixture()
    expected = becke_partition_weights(points, centers, parent, a_matrix)
    actual, diagnostics = periodic_becke_parent_weights(
        points,
        centers,
        parent,
        torch.eye(3, dtype=points.dtype) * 100.0,
        a_matrix,
        candidate_count=len(centers) - 1,
        image_extent=0,
        point_tile=3,
    )
    torch.testing.assert_close(actual, expected, atol=2.0e-14, rtol=2.0e-14)
    assert diagnostics.image_offset_count == 1


def test_periodic_becke_common_translation_preserves_value_and_gradient():
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
    )

    points, centers, parent, a_matrix = _becke_fixture()
    points.requires_grad_(True)
    centers.requires_grad_(True)
    cell = torch.eye(3, dtype=points.dtype) * 9.0
    value, _ = periodic_becke_parent_weights(
        points, centers, parent, cell, a_matrix,
        candidate_count=8, image_extent=1, point_tile=3,
    )
    checkpointed, _ = periodic_becke_parent_weights(
        points,
        centers,
        parent,
        cell,
        a_matrix,
        candidate_count=8,
        image_extent=1,
        point_tile=3,
        checkpoint_tiles=True,
    )
    torch.testing.assert_close(checkpointed, value, atol=2.0e-13, rtol=2.0e-13)
    shift = torch.tensor([0.37, -0.29, 0.41], dtype=points.dtype)
    shifted, _ = periodic_becke_parent_weights(
        points + shift, centers + shift, parent, cell, a_matrix,
        candidate_count=8, image_extent=1, point_tile=3,
    )
    torch.testing.assert_close(shifted, value, atol=2.0e-13, rtol=2.0e-13)
    point_bar, center_bar = torch.autograd.grad(value.square().sum(), (points, centers))
    checkpoint_point_bar, checkpoint_center_bar = torch.autograd.grad(
        checkpointed.square().sum(), (points, centers)
    )
    torch.testing.assert_close(
        checkpoint_point_bar, point_bar, atol=2.0e-12, rtol=2.0e-12
    )
    torch.testing.assert_close(
        checkpoint_center_bar, center_bar, atol=2.0e-12, rtol=2.0e-12
    )
    # A common translation is an exact null direction.
    torch.testing.assert_close(
        point_bar.sum(0) + center_bar.sum(0),
        torch.zeros(3, dtype=points.dtype),
        atol=2.0e-12,
        rtol=0.0,
    )


def test_periodic_becke_native_batch_matches_independent_frames():
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
        periodic_becke_parent_weights_batch,
    )

    points, centers, parent, a_matrix = _becke_fixture()
    shift = torch.tensor([0.17, -0.11, 0.08], dtype=points.dtype)
    batched_points = torch.stack((points, points + shift)).requires_grad_(True)
    batched_centers = torch.stack((centers, centers + 0.5 * shift)).requires_grad_(
        True
    )
    cell = torch.eye(3, dtype=points.dtype) * 9.0
    actual, _ = periodic_becke_parent_weights_batch(
        batched_points,
        batched_centers,
        parent,
        cell,
        a_matrix,
        candidate_count=8,
        image_extent=1,
        point_tile=3,
    )
    expected = torch.stack(
        [
            periodic_becke_parent_weights(
                local_points,
                local_centers,
                parent,
                cell,
                a_matrix,
                candidate_count=8,
                image_extent=1,
                point_tile=3,
                custom_mixed=False,
            )[0]
            for local_points, local_centers in zip(
                batched_points, batched_centers, strict=True
            )
        ]
    )
    torch.testing.assert_close(actual, expected, atol=2.0e-13, rtol=2.0e-13)
    actual_bar = torch.autograd.grad(
        actual.square().sum(), (batched_points, batched_centers), create_graph=True
    )
    expected_bar = torch.autograd.grad(
        expected.square().sum(), (batched_points, batched_centers), create_graph=True
    )
    for value, reference in zip(actual_bar, expected_bar, strict=True):
        torch.testing.assert_close(value, reference, atol=2.0e-11, rtol=2.0e-11)
    actual_mixed = torch.autograd.grad(
        sum(value.square().sum() for value in actual_bar),
        (batched_points, batched_centers),
    )
    expected_mixed = torch.autograd.grad(
        sum(value.square().sum() for value in expected_bar),
        (batched_points, batched_centers),
    )
    for value, reference in zip(actual_mixed, expected_mixed, strict=True):
        torch.testing.assert_close(value, reference, atol=2.0e-10, rtol=2.0e-10)


def test_periodic_becke_candidate_blocking_preserves_value_and_gradient():
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
    )

    points, centers, parent, a_matrix = _becke_fixture()
    cell = torch.eye(3, dtype=points.dtype) * 9.0

    def evaluate(block, custom_mixed=False):
        live_points = points.clone().requires_grad_(True)
        live_centers = centers.clone().requires_grad_(True)
        value, _ = periodic_becke_parent_weights(
            live_points,
            live_centers,
            parent,
            cell,
            a_matrix,
            candidate_count=8,
            candidate_block=block,
            image_extent=1,
            point_tile=3,
            checkpoint_tiles=True,
            custom_mixed=custom_mixed,
        )
        bars = torch.autograd.grad(
            value.square().sum(), (live_points, live_centers), create_graph=True
        )
        mixed = torch.autograd.grad(
            sum(bar.square().sum() for bar in bars),
            (live_points, live_centers),
        )
        return value, bars, mixed

    authority = evaluate(64)
    for block in (1, 2, 5, 8):
        for custom_mixed in (False, True):
            actual = evaluate(block, custom_mixed=custom_mixed)
            for actual_group, expected_group in zip(actual, authority):
                if isinstance(actual_group, tuple):
                    for actual_value, expected_value in zip(
                        actual_group, expected_group
                    ):
                        torch.testing.assert_close(
                            actual_value,
                            expected_value,
                            atol=3.0e-11,
                            rtol=3.0e-11,
                        )
                else:
                    torch.testing.assert_close(
                        actual_group,
                        expected_group,
                        atol=3.0e-13,
                        rtol=3.0e-13,
                    )


def test_periodic_becke_streamed_topology_preserves_value_and_derivatives(
    monkeypatch,
):
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
    )

    points, centers, parent, a_matrix = _becke_fixture()
    cell = torch.eye(3, dtype=points.dtype) * 9.0

    def evaluate(atom_block):
        monkeypatch.setenv("NAO_BECKE_TOPOLOGY_ATOM_BLOCK", str(atom_block))
        live_points = points.clone().requires_grad_(True)
        live_centers = centers.clone().requires_grad_(True)
        value, _ = periodic_becke_parent_weights(
            live_points,
            live_centers,
            parent,
            cell,
            a_matrix,
            candidate_count=8,
            candidate_block=2,
            image_extent=1,
            point_tile=3,
            checkpoint_tiles=True,
            custom_mixed=True,
        )
        bars = torch.autograd.grad(
            value.square().sum(), (live_points, live_centers), create_graph=True
        )
        mixed = torch.autograd.grad(
            sum(bar.square().sum() for bar in bars),
            (live_points, live_centers),
        )
        return value, bars, mixed

    authority = evaluate(len(centers))
    for atom_block in (1, 2):
        actual = evaluate(atom_block)
        for actual_group, expected_group in zip(actual, authority):
            if isinstance(actual_group, tuple):
                for actual_value, expected_value in zip(
                    actual_group, expected_group, strict=True
                ):
                    torch.testing.assert_close(
                        actual_value, expected_value, atol=3.0e-11, rtol=3.0e-11
                    )
            else:
                torch.testing.assert_close(
                    actual_group, expected_group, atol=3.0e-13, rtol=3.0e-13
                )

def test_periodic_becke_native_first_order_matches_autograd_authority():
    if not torch.cuda.is_available():
        return
    from model.pbe_operator.periodic_xc_grid import (
        periodic_becke_parent_weights,
    )

    points, centers, parent, a_matrix = _becke_fixture()
    cell = torch.eye(3, dtype=points.dtype) * 9.0
    direction = torch.linspace(
        -0.7, 0.9, len(points), dtype=points.dtype, device="cuda"
    )

    def evaluate(native):
        live_points = points.cuda().requires_grad_(True)
        live_centers = centers.cuda().requires_grad_(True)
        value, _ = periodic_becke_parent_weights(
            live_points,
            live_centers,
            parent.cuda(),
            cell.cuda(),
            a_matrix.cuda(),
            candidate_count=8,
            candidate_block=3,
            image_extent=1,
            point_tile=3,
            native_first_order=native,
        )
        bars = torch.autograd.grad(
            torch.dot(value, direction), (live_points, live_centers)
        )
        return value, bars

    actual = evaluate(True)
    expected = evaluate(False)
    torch.testing.assert_close(actual[0], expected[0], atol=3.0e-12, rtol=3.0e-12)
    for value, reference in zip(actual[1], expected[1], strict=True):
        torch.testing.assert_close(value, reference, atol=3.0e-11, rtol=3.0e-11)


def test_uniform_periodic_xc_energy_matrix_and_force_are_one_autograd_functional():
    from pyscf.pbc import gto

    from model.pbe_operator.periodic_xc_grid import (
        PeriodicUniformXCFunctional,
    )
    from model.grids.ao import extract_basis

    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 8.0
    cell.atom = [("H", (2.0, 2.0, 2.0)), ("H", (3.4, 2.0, 2.0))]
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.precision = 1.0e-10
    cell.verbose = 0
    cell.build()
    dtype = torch.float64
    basis = extract_basis(cell, dtype=dtype)
    positions = torch.tensor(cell.atom_coords(), dtype=dtype, requires_grad=True)
    density = torch.eye(cell.nao_nr(), dtype=dtype) * 0.4
    functional = PeriodicUniformXCFunctional(
        # An odd half-cell mesh avoids placing a Cartesian point exactly on a
        # nucleus; exact-centre compact-Gaussian force regularity is covered by
        # the evaluator's dedicated tests rather than this XC contract test.
        basis, torch.tensor(cell.lattice_vectors(), dtype=dtype), (11, 11, 11),
        compact_relative_amplitude=1.0e-12,
        compact_maximum_radius=20.0,
        coordinate_tile_points=256,
        contraction_tile_points=16,
    )
    energy, vxc, force = functional.energy_vxc_force(density, positions)

    live_density = density.clone().requires_grad_(True)
    live_positions = positions.detach().clone().requires_grad_(True)
    authority = functional.energy(live_density, live_positions)
    vxc_ref, position_grad = torch.autograd.grad(authority, (live_density, live_positions))
    torch.testing.assert_close(energy, authority, atol=2.0e-12, rtol=2.0e-12)
    vxc_ref = 0.5 * (vxc_ref + vxc_ref.T)
    torch.testing.assert_close(vxc, vxc_ref, atol=2.0e-11, rtol=2.0e-11)
    torch.testing.assert_close(force, -position_grad, atol=2.0e-11, rtol=2.0e-11)
    torch.testing.assert_close(vxc, vxc.T, atol=2.0e-13, rtol=0.0)
