from __future__ import annotations

import torch
import pytest

from model.nao.multipole_metric import (
    affine_constrained_conjugate_gradient_operator,
    affine_multi_constrained_conjugate_gradient_operator,
    AuxiliaryMomentMap,
    ConstrainedCompactMetricSolver,
    MultiConstraintCompactMetricSolver,
    NearFarCoulombMetric,
    conjugate_gradient_metric,
    conjugate_gradient_operator,
    orthogonal_constraint_projector,
)


def test_stateful_compact_metric_solver_conserves_charge_and_warm_starts():
    dtype = torch.float64
    charge = torch.tensor([1.0, 1.0, 0.5], dtype=dtype)
    metric = torch.tensor(
        [[3.0, 0.2, 0.1], [0.2, 2.4, 0.3], [0.1, 0.3, 1.8]],
        dtype=dtype,
    )
    solver = ConstrainedCompactMetricSolver(
        lambda vector: metric @ vector,
        charge,
        2.0,
        preconditioner=lambda vector: vector / torch.diagonal(metric),
        tolerance=1e-12,
    )
    first = solver(torch.tensor([0.4, -0.2, 0.7], dtype=dtype))
    assert solver.last_result is not None
    assert abs(float(torch.dot(charge, first)) - 2.0) < 1e-12
    assert float(solver.last_result.relative_residual) < 1e-11
    second = solver(metric @ first)
    assert solver.last_result is not None
    assert solver.last_result.iterations == 0
    torch.testing.assert_close(second, first)
    solver.reset()
    assert solver.last_result is None


def test_stateful_compact_metric_solver_rejects_unconverged_result():
    dtype = torch.float64
    metric = torch.diag(torch.tensor([1.0, 3.0, 10.0], dtype=dtype))
    solver = ConstrainedCompactMetricSolver(
        lambda vector: metric @ vector,
        torch.ones(3, dtype=dtype),
        1.0,
        tolerance=1e-14,
        maximum_iterations=1,
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        solver(torch.tensor([0.2, -0.4, 0.7], dtype=dtype))


def test_affine_constrained_pcg_conserves_charge_and_avoids_charged_mode():
    dtype = torch.float64
    # Indefinite only along the constrained charge direction.
    charge = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)
    normalized = charge / torch.linalg.vector_norm(charge)
    metric = torch.eye(3, dtype=dtype) - 1.2 * torch.outer(
        normalized, normalized
    )
    rhs = torch.tensor([0.4, -0.2, 0.7], dtype=dtype)
    target = torch.tensor(2.5, dtype=dtype)
    solution, iterations, residual = (
        affine_constrained_conjugate_gradient_operator(
            lambda vector: metric @ vector,
            rhs,
            charge,
            target,
            tolerance=1e-12,
        )
    )
    assert iterations <= 2
    assert float(residual) < 1e-12
    torch.testing.assert_close(torch.dot(charge, solution), target)
    projected_residual = rhs - metric @ solution
    projected_residual = projected_residual - charge * (
        torch.dot(charge, projected_residual) / torch.dot(charge, charge)
    )
    torch.testing.assert_close(
        projected_residual, torch.zeros_like(projected_residual), atol=1e-12, rtol=0
    )


def test_multi_constraint_pcg_preserves_disconnected_component_charges():
    dtype = torch.float64
    factor = torch.tensor(
        [
            [1.2, 0.1, 0.0, 0.2],
            [0.3, 1.4, 0.1, 0.0],
            [0.0, 0.2, 1.1, 0.1],
            [0.1, 0.0, 0.2, 1.3],
        ],
        dtype=dtype,
    )
    metric = factor @ factor.mT + 0.2 * torch.eye(4, dtype=dtype)
    constraints = torch.tensor(
        [[1.0, 0.0], [0.5, 0.0], [0.0, 1.0], [0.0, 0.5]],
        dtype=dtype,
    )
    targets = torch.tensor([2.0, 3.0], dtype=dtype)
    rhs = torch.tensor([0.4, -0.2, 0.7, 0.1], dtype=dtype)
    solution, iterations, residual = (
        affine_multi_constrained_conjugate_gradient_operator(
            lambda vector: metric @ vector,
            rhs,
            constraints,
            targets,
            tolerance=1e-12,
        )
    )
    assert iterations <= 4
    assert float(residual) < 1e-11
    torch.testing.assert_close(constraints.mT @ solution, targets)

    solver = MultiConstraintCompactMetricSolver(
        lambda vector: metric @ vector,
        constraints,
        targets,
        preconditioner=lambda vector: vector / torch.diagonal(metric),
        tolerance=1e-12,
    )
    solved = solver(rhs)
    torch.testing.assert_close(solved, solution, atol=1e-11, rtol=1e-11)
    assert solver.last_result is not None
    assert float(solver.last_result.charge_error) < 1e-12


def _metric():
    generator = torch.Generator().manual_seed(83)
    naux, rank = 13, 5
    mapping = torch.randint(rank, (naux,), generator=generator)
    moments = torch.randn(naux, dtype=torch.float64, generator=generator)
    near_factor = torch.randn(naux, naux, dtype=torch.float64, generator=generator)
    near = near_factor @ near_factor.mT
    far_factor = torch.randn(rank, rank, dtype=torch.float64, generator=generator)
    far = far_factor @ far_factor.mT
    row, column = torch.meshgrid(torch.arange(naux), torch.arange(naux), indexing="ij")
    metric = NearFarCoulombMetric(
        near_row=row.reshape(-1),
        near_column=column.reshape(-1),
        near_value=near.reshape(-1),
        moment_map=AuxiliaryMomentMap(
            auxiliary_to_far=mapping,
            auxiliary_moment=moments,
            far_rank=rank,
        ),
        far_interaction=far,
        diagonal_shift=0.5,
    )
    expansion = torch.zeros(rank, naux, dtype=torch.float64)
    expansion[mapping, torch.arange(naux)] = moments
    dense = near + expansion.mT @ far @ expansion + 0.5 * torch.eye(naux, dtype=torch.float64)
    return metric, dense


def test_near_far_metric_application_matches_dense_matrix():
    metric, dense = _metric()
    vector = torch.linspace(-1.0, 1.0, dense.shape[0], dtype=torch.float64)
    torch.testing.assert_close(metric.apply(vector), dense @ vector)
    torch.testing.assert_close(metric.dense(), dense)


def test_preconditioned_cg_matches_dense_solve():
    metric, dense = _metric()
    rhs = torch.linspace(0.2, 1.1, dense.shape[0], dtype=torch.float64)
    solution, iterations, residual = conjugate_gradient_metric(
        metric,
        rhs,
        diagonal_preconditioner=torch.diagonal(dense),
        tolerance=1e-11,
    )
    torch.testing.assert_close(solution, torch.linalg.solve(dense, rhs), atol=2e-10, rtol=2e-10)
    assert iterations < dense.shape[0] * 2
    assert residual < 1e-10


def test_generic_operator_pcg_supports_warm_start():
    _metric_value, dense = _metric()
    rhs = torch.linspace(-0.3, 0.9, dense.shape[0], dtype=torch.float64)
    exact = torch.linalg.solve(dense, rhs)
    initial = exact + 1e-4
    solution, iterations, residual = conjugate_gradient_operator(
        lambda vector: dense @ vector,
        rhs,
        diagonal_preconditioner=torch.diagonal(dense),
        tolerance=1e-11,
        initial=initial,
    )
    torch.testing.assert_close(solution, exact, atol=2e-10, rtol=2e-10)
    assert iterations < dense.shape[0] * 2
    assert residual < 1e-10


def test_generic_operator_pcg_accepts_callable_preconditioner():
    _metric_value, dense = _metric()
    rhs = torch.linspace(0.1, 0.8, dense.shape[0], dtype=torch.float64)
    solution, _iterations, _residual = conjugate_gradient_operator(
        lambda vector: dense @ vector,
        rhs,
        preconditioner=lambda vector: vector / torch.diagonal(dense),
        tolerance=1e-11,
    )
    torch.testing.assert_close(solution, torch.linalg.solve(dense, rhs), atol=2e-10, rtol=2e-10)


def test_generic_operator_pcg_rejects_indefinite_operator():
    rhs = torch.ones(3, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="not positive definite"):
        conjugate_gradient_operator(
            lambda vector: -vector,
            rhs,
            maximum_iterations=2,
        )


def test_projected_pcg_solves_positive_subspace():
    diagonal = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    projector = orthogonal_constraint_projector(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    rhs = torch.tensor([7.0, 1.0, -2.0], dtype=torch.float64)
    solution, _iterations, residual = conjugate_gradient_operator(
        lambda vector: diagonal * vector,
        rhs,
        projector=projector.apply,
        tolerance=1e-12,
    )
    torch.testing.assert_close(
        solution,
        torch.tensor([0.0, 0.5, -0.5], dtype=torch.float64),
    )
    assert residual < 1e-12
    assert torch.dot(projector.orthonormal_constraints[:, 0], solution).abs() < 1e-14
