from __future__ import annotations

import pytest
import torch

from model.hybrid.overlap_moment import (
    compile_owner_block_product_gram_chart,
    compile_sparse_pair_feature_chart,
    compile_sparse_pair_feature_chart_from_csr_support,
    fixed_residual_overlap_moment_weights,
    iterative_overlap_moment_weights,
    local_overlap_moment_weights,
    overlap_moment_point_context,
    overlap_moment_relative_residual,
    overlap_moment_weights,
    radially_screen_overlap_chart,
    sparse_pair_feature_gram_action,
)


def test_owner_block_product_gram_matches_dense_actions_and_gradients() -> None:
    generator = torch.Generator().manual_seed(2026)
    owners = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.long)
    support = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        dtype=torch.float64,
    )
    raw_chart = torch.randn(7, 5, dtype=torch.float64, generator=generator)
    chart = (raw_chart * support).requires_grad_(True)
    raw_metric = torch.randn(5, 5, dtype=torch.float64, generator=generator)
    overlap = (raw_metric @ raw_metric.mT + torch.eye(5, dtype=torch.float64)).requires_grad_(True)
    initial = torch.randn(7, dtype=torch.float64, generator=generator).requires_grad_(True)
    topology = compile_owner_block_product_gram_chart(chart, owners)

    dense, _ = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=3,
        ridge=2.0e-3,
        initial_weights=initial,
    )
    blocked, telemetry = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=3,
        ridge=2.0e-3,
        initial_weights=initial,
        owner_block_gram=topology,
    )
    torch.testing.assert_close(blocked, dense, rtol=2.0e-13, atol=2.0e-13)
    assert telemetry.gram_action == "owner-block-point-gram"

    direction = torch.randn(7, dtype=torch.float64, generator=generator)
    dense_gradients = torch.autograd.grad(
        torch.dot(dense, direction), (chart, overlap, initial), retain_graph=True
    )
    blocked_gradients = torch.autograd.grad(
        torch.dot(blocked, direction), (chart, overlap, initial)
    )
    # The topology treats zeros outside the declared compact support as
    # structural.  Their hypothetical derivative with respect to becoming
    # nonzero is intentionally absent; the physical C2 cutoff also has zero
    # derivative there.  Compare live derivatives on the retained support.
    blocked_gradients = (
        blocked_gradients[0] * support,
        blocked_gradients[1],
        blocked_gradients[2],
    )
    dense_gradients = (
        dense_gradients[0] * support,
        dense_gradients[1],
        dense_gradients[2],
    )
    for actual, expected in zip(blocked_gradients, dense_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2.0e-11, atol=2.0e-11)


def test_overlap_moment_relative_residual_is_differentiable_and_does_not_solve() -> None:
    torch.manual_seed(412)
    chart = torch.randn(9, 4, dtype=torch.float64)
    raw = torch.randn(4, 4, dtype=torch.float64)
    overlap = raw @ raw.mT + 0.2 * torch.eye(4, dtype=torch.float64)
    weights = torch.randn(9, dtype=torch.float64, requires_grad=True)
    actual = overlap_moment_relative_residual(
        chart, overlap, weights, ridge=2.0e-4
    )
    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    gram = (chart @ chart.mT).square() @ weights + 2.0e-4 * weights
    expected = (gram - right).norm() / right.norm()
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual, weights)[0]
    assert torch.isfinite(gradient).all()


def test_radial_overlap_chart_screen_is_compact_and_differentiable() -> None:
    chart = torch.ones(3, 2, dtype=torch.float64, requires_grad=True)
    points = torch.tensor(
        [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    atoms = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    owners = torch.tensor([0, 1], dtype=torch.long)
    screened = radially_screen_overlap_chart(
        chart, points, atoms, owners, cutoff=2.0, onset_fraction=0.5
    )
    assert screened[0, 0] == 1.0
    assert screened[0, 1] == 0.0
    assert screened[2, 0] == 0.0
    assert screened[2, 1] == 1.0
    assert torch.autograd.gradcheck(
        lambda local_chart, local_points, local_atoms: radially_screen_overlap_chart(
            local_chart,
            local_points,
            local_atoms,
            owners,
            cutoff=2.0,
            onset_fraction=0.5,
        ),
        (chart, points, atoms),
        eps=1.0e-6,
        atol=2.0e-5,
        rtol=2.0e-4,
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(17)
    chart = torch.randn(9, 5, dtype=torch.float64, generator=generator)
    chart = chart / chart.square().sum(dim=1, keepdim=True).sqrt()
    seed = torch.randn(5, 5, dtype=torch.float64, generator=generator)
    overlap = seed @ seed.mT + 0.5 * torch.eye(5, dtype=torch.float64)
    return chart, overlap


def test_one_shot_point_context_matches_explicit_gram_actions() -> None:
    chart, overlap = _inputs()
    native = torch.linspace(0.2, 1.0, chart.shape[0], dtype=chart.dtype)
    ridge = 3.0e-3
    actual = overlap_moment_point_context(
        chart, overlap, native, ridge=ridge
    )

    gram = (chart @ chart.mT).square() + ridge * torch.eye(
        chart.shape[0], dtype=chart.dtype
    )
    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    expected = torch.stack(
        (right, gram @ native, right - gram @ native, gram @ torch.ones_like(native)),
        dim=-1,
    )
    scale = expected.square().mean(dim=0).sqrt()
    torch.testing.assert_close(actual, expected / scale[None])


def test_one_shot_point_context_retains_chart_and_overlap_derivatives() -> None:
    chart, overlap = _inputs()
    chart.requires_grad_(True)
    overlap.requires_grad_(True)
    native = torch.linspace(0.2, 1.0, chart.shape[0], dtype=chart.dtype)
    assert torch.autograd.gradcheck(
        lambda local_chart, local_overlap: overlap_moment_point_context(
            local_chart, local_overlap, native, ridge=1.0e-3
        ),
        (chart, overlap),
        eps=1.0e-6,
        atol=3.0e-5,
        rtol=3.0e-4,
    )


def test_overlap_moment_implicit_value_matches_cholesky_authority() -> None:
    chart, overlap = _inputs()
    expected = overlap_moment_weights(
        chart, overlap, ridge=1.0e-3, implicit_backward=False
    )
    actual = overlap_moment_weights(chart, overlap, ridge=1.0e-3)
    torch.testing.assert_close(actual, expected, rtol=1.0e-13, atol=1.0e-13)


def test_overlap_moment_implicit_vjp_matches_cholesky_authority() -> None:
    chart, overlap = _inputs()
    probe = torch.linspace(-0.7, 0.9, chart.shape[0], dtype=chart.dtype)

    authority_chart = chart.detach().clone().requires_grad_(True)
    authority_overlap = overlap.detach().clone().requires_grad_(True)
    authority_weights = overlap_moment_weights(
        authority_chart,
        authority_overlap,
        ridge=1.0e-3,
        implicit_backward=False,
    )
    authority_loss = (probe * authority_weights).sum()
    authority_gradients = torch.autograd.grad(
        authority_loss, (authority_chart, authority_overlap)
    )

    implicit_chart = chart.detach().clone().requires_grad_(True)
    implicit_overlap = overlap.detach().clone().requires_grad_(True)
    implicit_weights = overlap_moment_weights(
        implicit_chart, implicit_overlap, ridge=1.0e-3
    )
    implicit_loss = (probe * implicit_weights).sum()
    implicit_gradients = torch.autograd.grad(
        implicit_loss, (implicit_chart, implicit_overlap)
    )

    for actual, expected in zip(
        implicit_gradients, authority_gradients, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=2.0e-11, atol=2.0e-11)


def test_overlap_moment_implicit_gradient_matches_finite_difference() -> None:
    chart, overlap = _inputs()
    chart.requires_grad_(True)
    overlap.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda local_chart, local_overlap: overlap_moment_weights(
            local_chart, local_overlap, ridge=1.0e-3
        ),
        (chart, overlap),
        eps=1.0e-6,
        atol=2.0e-5,
        rtol=2.0e-4,
    )


def _local_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    chart, overlap = _inputs()
    owners = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [2.4, -0.1, 0.3]],
        dtype=torch.float64,
    )
    return chart, overlap, owners, positions


def test_local_overlap_moment_implicit_vjp_matches_cholesky_authority() -> None:
    chart, overlap, owners, positions = _local_inputs()
    probe = torch.linspace(-0.4, 0.7, chart.shape[0], dtype=chart.dtype)

    authority_inputs = tuple(
        value.detach().clone().requires_grad_(True)
        for value in (chart, overlap, positions)
    )
    authority, _telemetry = local_overlap_moment_weights(
        authority_inputs[0],
        authority_inputs[1],
        owners,
        authority_inputs[2],
        cutoff=2.0,
        onset_fraction=0.5,
        ridge=1.0e-3,
        implicit_backward=False,
    )
    authority_gradients = torch.autograd.grad(
        (probe * authority).sum(), authority_inputs
    )

    implicit_inputs = tuple(
        value.detach().clone().requires_grad_(True)
        for value in (chart, overlap, positions)
    )
    implicit, telemetry = local_overlap_moment_weights(
        implicit_inputs[0],
        implicit_inputs[1],
        owners,
        implicit_inputs[2],
        cutoff=2.0,
        onset_fraction=0.5,
        ridge=1.0e-3,
    )
    implicit_gradients = torch.autograd.grad((probe * implicit).sum(), implicit_inputs)

    torch.testing.assert_close(implicit, authority, rtol=1.0e-13, atol=1.0e-13)
    for actual, expected in zip(
        implicit_gradients, authority_gradients, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=5.0e-10, atol=5.0e-10)
    assert telemetry.maximum_atoms_per_subdomain == 3
    assert telemetry.maximum_points_per_subdomain == 9


def test_local_overlap_moment_equals_global_when_every_subdomain_is_global() -> None:
    chart, overlap, owners, positions = _local_inputs()
    expected = overlap_moment_weights(chart, overlap, ridge=1.0e-3)
    actual, telemetry = local_overlap_moment_weights(
        chart,
        overlap,
        owners,
        positions,
        cutoff=100.0,
        onset_fraction=0.99,
        ridge=1.0e-3,
    )
    torch.testing.assert_close(actual, expected, rtol=2.0e-11, atol=2.0e-11)
    assert telemetry.maximum_points_per_subdomain == chart.shape[0]


def test_iterative_overlap_moment_matches_global_and_implicit_gradient() -> None:
    chart, overlap, owners, _positions = _local_inputs()
    expected_chart = chart.detach().clone().requires_grad_(True)
    expected_overlap = overlap.detach().clone().requires_grad_(True)
    expected = overlap_moment_weights(
        expected_chart, expected_overlap, ridge=1.0e-3
    )
    probe = torch.linspace(-0.8, 0.6, chart.shape[0], dtype=chart.dtype)
    expected_gradients = torch.autograd.grad(
        torch.dot(expected, probe), (expected_chart, expected_overlap)
    )

    actual_chart = chart.detach().clone().requires_grad_(True)
    actual_overlap = overlap.detach().clone().requires_grad_(True)
    actual, telemetry = iterative_overlap_moment_weights(
        actual_chart,
        actual_overlap,
        owners,
        iterations=18,
        ridge=1.0e-3,
    )
    actual_gradients = torch.autograd.grad(
        torch.dot(actual, probe), (actual_chart, actual_overlap)
    )
    torch.testing.assert_close(actual, expected, rtol=2.0e-9, atol=2.0e-9)
    for observed, reference in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(observed, reference, rtol=2.0e-8, atol=2.0e-8)
    assert telemetry.dense_point_pair_scalars == 0
    assert telemetry.relative_residual < 1.0e-10


def test_truncated_warm_iterative_overlap_moment_gradient_is_algorithmic() -> None:
    """Warm truncated PCG must differentiate its iterations, not an exact solve."""

    chart, overlap, owners, _positions = _local_inputs()
    initial = torch.linspace(
        -0.15, 0.25, chart.shape[0], dtype=chart.dtype
    )
    chart.requires_grad_(True)
    overlap.requires_grad_(True)
    initial.requires_grad_(True)

    def truncated(
        local_chart: torch.Tensor,
        local_overlap: torch.Tensor,
        local_initial: torch.Tensor,
    ) -> torch.Tensor:
        weights, _telemetry = iterative_overlap_moment_weights(
            local_chart,
            local_overlap,
            owners,
            iterations=4,
            ridge=1.0e-3,
            initial_weights=local_initial,
            implicit_backward=False,
        )
        return weights

    assert torch.autograd.gradcheck(
        truncated,
        (chart, overlap, initial),
        eps=1.0e-6,
        atol=3.0e-5,
        rtol=3.0e-4,
    )


def test_fixed_residual_overlap_moment_is_solver_free_and_differentiable() -> None:
    chart, overlap, owners, _positions = _local_inputs()
    initial = torch.linspace(-0.15, 0.25, chart.shape[0], dtype=chart.dtype)
    chart.requires_grad_(True)
    overlap.requires_grad_(True)
    initial.requires_grad_(True)

    def fixed_map(
        local_chart: torch.Tensor,
        local_overlap: torch.Tensor,
        local_initial: torch.Tensor,
    ) -> torch.Tensor:
        weights, telemetry = fixed_residual_overlap_moment_weights(
            local_chart,
            local_overlap,
            owners,
            iterations=4,
            ridge=1.0e-3,
            initial_weights=local_initial,
        )
        assert telemetry.preconditioner == "analytic-gram-row-sum"
        assert telemetry.block_jacobi_scalars == 0
        return weights

    before, _ = fixed_residual_overlap_moment_weights(
        chart.detach(),
        overlap.detach(),
        owners,
        iterations=1,
        ridge=1.0e-3,
        initial_weights=initial.detach(),
    )
    after, _ = fixed_residual_overlap_moment_weights(
        chart.detach(),
        overlap.detach(),
        owners,
        iterations=8,
        ridge=1.0e-3,
        initial_weights=initial.detach(),
    )
    authority = overlap_moment_weights(
        chart.detach(), overlap.detach(), ridge=1.0e-3
    )
    assert torch.linalg.vector_norm(after - authority) < torch.linalg.vector_norm(
        before - authority
    )
    assert torch.autograd.gradcheck(
        fixed_map,
        (chart, overlap, initial),
        eps=1.0e-6,
        atol=3.0e-5,
        rtol=3.0e-4,
    )


def test_fixed_residual_identity_path_can_be_disabled() -> None:
    chart, overlap, owners, _positions = _local_inputs()
    initial = torch.linspace(-0.15, 0.25, chart.shape[0], dtype=chart.dtype)
    weights, _telemetry = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=4,
        ridge=1.0e-3,
        identity_update_scale=0.0,
        initial_weights=initial,
    )
    torch.testing.assert_close(weights, initial)


def test_fixed_residual_flat_ragged_modes_match_owner_reductions() -> None:
    chart, overlap = _inputs()
    owners = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    generator = torch.Generator().manual_seed(43)
    left = torch.randn(9, 3, dtype=torch.float64, generator=generator)
    right = torch.randn(9, 3, dtype=torch.float64, generator=generator)
    coefficients = torch.randn(2, 3, 3, dtype=torch.float64, generator=generator)
    initial = torch.linspace(-0.15, 0.25, chart.shape[0], dtype=chart.dtype)

    actual, _telemetry = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=2,
        ridge=1.0e-3,
        identity_update_scale=0.4,
        initial_weights=initial,
        local_left_modes=left,
        local_right_modes=right,
        local_mode_coefficients=coefficients,
    )

    def normalize(value: torch.Tensor) -> torch.Tensor:
        norm = value.new_zeros(3, value.shape[-1])
        norm.index_add_(0, owners, value.square())
        return value / norm.index_select(0, owners).sqrt()

    left_normalized = normalize(left)
    right_normalized = normalize(right)
    gram = (chart @ chart.mT).square()
    matrix = gram + 1.0e-3 * torch.eye(9, dtype=chart.dtype)
    rhs = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    row_sum = matrix.sum(dim=-1)
    expected = initial
    for layer in range(2):
        residual = (rhs - matrix @ expected) / row_sum
        amplitudes = torch.zeros(3, 3, dtype=chart.dtype)
        amplitudes.index_add_(0, owners, right_normalized * residual[:, None])
        amplitudes = amplitudes * coefficients[layer]
        correction = (
            left_normalized * amplitudes.index_select(0, owners)
        ).sum(dim=-1)
        expected = expected + 0.4 * residual + correction

    torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)


def test_fixed_residual_flat_and_rectangular_modes_are_identical() -> None:
    chart, overlap, owners, _positions = _local_inputs()
    generator = torch.Generator().manual_seed(47)
    left = torch.randn(3, 3, 2, dtype=torch.float64, generator=generator)
    right = torch.randn(3, 3, 2, dtype=torch.float64, generator=generator)
    coefficients = torch.randn(3, 3, 2, dtype=torch.float64, generator=generator)
    initial = torch.linspace(-0.1, 0.2, chart.shape[0], dtype=chart.dtype)
    rectangular, _ = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=3,
        ridge=1.0e-3,
        initial_weights=initial,
        local_left_modes=left,
        local_right_modes=right,
        local_mode_coefficients=coefficients,
    )
    flat, _ = fixed_residual_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=3,
        ridge=1.0e-3,
        initial_weights=initial,
        local_left_modes=left.flatten(0, 1),
        local_right_modes=right.flatten(0, 1),
        local_mode_coefficients=coefficients,
    )
    torch.testing.assert_close(flat, rectangular, rtol=1.0e-13, atol=1.0e-13)


def test_sparse_pair_feature_action_and_gradient_match_dense_gram() -> None:
    generator = torch.Generator().manual_seed(31)
    support = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    rows, columns = torch.where(support)
    active_values = torch.randn(
        rows.numel(), dtype=torch.float64, generator=generator
    ).requires_grad_(True)
    chart = torch.zeros(7, 6, dtype=torch.float64).index_put(
        (rows, columns), active_values
    )
    vector = torch.randn(7, dtype=torch.float64, generator=generator).requires_grad_(True)
    topology = compile_sparse_pair_feature_chart(chart)
    actual = sparse_pair_feature_gram_action(chart, vector, topology)
    expected = (chart @ chart.mT).square() @ vector
    torch.testing.assert_close(actual, expected, rtol=2.0e-15, atol=2.0e-15)
    actual_gradient = torch.autograd.grad(
        actual.square().sum(), (active_values, vector), retain_graph=True
    )
    expected_gradient = torch.autograd.grad(
        expected.square().sum(), (active_values, vector)
    )
    for observed, reference in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(observed, reference, rtol=3.0e-14, atol=3.0e-14)
    assert topology.telemetry.retained_pair_values < (
        topology.telemetry.formal_pair_values
    )
    with pytest.raises(MemoryError, match="hard limit"):
        compile_sparse_pair_feature_chart(chart, maximum_pair_values=1)


def test_sparse_pair_feature_fixed_pcg_matches_dense_fixed_pcg() -> None:
    generator = torch.Generator().manual_seed(43)
    support = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    rows, columns = torch.where(support)
    values = torch.randn(
        rows.numel(), dtype=torch.float64, generator=generator
    ).requires_grad_(True)
    chart = torch.zeros(6, 5, dtype=torch.float64).index_put(
        (rows, columns), values
    )
    seed = torch.randn(5, 5, dtype=torch.float64, generator=generator)
    overlap = (seed @ seed.mT + torch.eye(5, dtype=torch.float64)).requires_grad_(True)
    owners = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    initial = torch.randn(6, dtype=torch.float64, generator=generator).requires_grad_(True)
    topology = compile_sparse_pair_feature_chart(chart)
    metric_features = topology.metric_features_from_dense_overlap(chart, overlap)
    dense, _dense_telemetry = iterative_overlap_moment_weights(
        chart,
        overlap,
        owners,
        iterations=4,
        initial_weights=initial,
        implicit_backward=False,
    )
    sparse, telemetry = iterative_overlap_moment_weights(
        chart,
        None,
        owners,
        iterations=4,
        initial_weights=initial,
        implicit_backward=False,
        sparse_pair_features=topology,
        sparse_overlap_metric_features=metric_features,
    )
    torch.testing.assert_close(sparse, dense, rtol=2.0e-13, atol=2.0e-13)
    probe = torch.randn(6, dtype=torch.float64, generator=generator)
    dense_gradients = torch.autograd.grad(
        torch.dot(dense, probe), (values, overlap, initial), retain_graph=True
    )
    sparse_gradients = torch.autograd.grad(
        torch.dot(sparse, probe), (values, overlap, initial)
    )
    for observed, reference in zip(sparse_gradients, dense_gradients, strict=True):
        torch.testing.assert_close(observed, reference, rtol=3.0e-12, atol=3.0e-12)
    assert telemetry.gram_action == "sparse-symmetric-ao-pair-features"
    assert telemetry.right_hand_side == "sparse-screened-overlap-features"


def test_sparse_pair_feature_storage_scales_linearly_for_local_replicas() -> None:
    """Bounded row support must not acquire a hidden quadratic system term."""

    generator = torch.Generator().manual_seed(59)
    points_per_atom = 2
    aos_per_atom = 3
    retained_ao_values_per_atom = points_per_atom * aos_per_atom
    retained_pair_values_per_atom = points_per_atom * (
        aos_per_atom * (aos_per_atom + 1) // 2
    )
    unique_pair_features_per_atom = aos_per_atom * (aos_per_atom + 1) // 2

    for atoms in (1, 2, 4, 8):
        points = atoms * points_per_atom
        aos = atoms * aos_per_atom
        chart = torch.zeros(points, aos, dtype=torch.float64)
        for atom in range(atoms):
            row_slice = slice(
                atom * points_per_atom, (atom + 1) * points_per_atom
            )
            column_slice = slice(atom * aos_per_atom, (atom + 1) * aos_per_atom)
            chart[row_slice, column_slice] = torch.randn(
                points_per_atom,
                aos_per_atom,
                dtype=chart.dtype,
                generator=generator,
            )

        topology = compile_sparse_pair_feature_chart(chart)
        support_points, support_aos = torch.where(chart != 0.0)
        support_counts = torch.bincount(support_points, minlength=points)
        support_offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.long),
                torch.cumsum(support_counts, dim=0),
            )
        )
        csr_topology = compile_sparse_pair_feature_chart_from_csr_support(
            support_aos,
            support_offsets,
            ao_dimension=aos,
        )
        for name in (
            "point_indices",
            "feature_indices",
            "feature_left_ao_indices",
            "feature_right_ao_indices",
            "row_offsets",
        ):
            assert torch.equal(getattr(csr_topology, name), getattr(topology, name))
        assert csr_topology.telemetry == topology.telemetry
        telemetry = topology.telemetry
        assert telemetry.retained_ao_values == (
            atoms * retained_ao_values_per_atom
        )
        assert telemetry.retained_pair_values == (
            atoms * retained_pair_values_per_atom
        )
        assert telemetry.unique_ao_pair_features == (
            atoms * unique_pair_features_per_atom
        )

        vector = torch.randn(points, dtype=chart.dtype, generator=generator)
        expected = (chart @ chart.mT).square() @ vector
        actual = sparse_pair_feature_gram_action(chart, vector, topology)
        torch.testing.assert_close(actual, expected, rtol=2.0e-15, atol=2.0e-15)
