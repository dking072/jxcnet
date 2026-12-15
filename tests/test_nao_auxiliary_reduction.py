from __future__ import annotations

import torch

from model.nao.auxiliary_reduction import (
    AtomwiseCoulombRankReduction,
    ReducedAuxiliaryCoulombOperator,
    compile_atomwise_coulomb_rank_reduction,
    compile_coulomb_rank_reduction,
    exact_neutral_inverse_preconditioner,
    exact_neutral_coordinate_preconditioner,
    neutral_subspace_basis,
    physical_mode_relevance,
    reduced_metric_apply,
)
from model.nao.multipole_metric import ConstrainedCompactMetricSolver, NeutralCoordinateMetricSolver


class _DenseQ:
    def __init__(self, matrix):
        self.matrix = matrix

    def apply_Q(self, coefficients, centers, points):
        del centers, points
        return self.matrix @ coefficients

    def apply_QT(self, density, centers, points):
        del centers, points
        return self.matrix.mT @ density


def _authority():
    dtype = torch.float64
    charge = torch.tensor([1.0, 0.7, 0.2, -0.1], dtype=dtype)
    neutral = neutral_subspace_basis(charge)
    eigenvalues = torch.tensor([4.0, 0.8, 1e-9], dtype=dtype)
    metric = (
        2.0 * torch.outer(charge, charge)
        + neutral @ torch.diag(eigenvalues) @ neutral.mT
    )
    return metric, charge


def test_rank_reduction_removes_only_weak_neutral_modes():
    metric, charge = _authority()
    reduction = compile_coulomb_rank_reduction(
        metric, charge, relative_threshold=1e-8
    )
    assert reduction.full_rank == 4
    assert reduction.reduced_rank == 3
    assert int(reduction.retained_neutral.sum()) == 2
    reduced = reduction.reduce_metric(metric)
    assert float(torch.linalg.eigvalsh(reduced).min()) > 0.0
    torch.testing.assert_close(
        reduction.charge_reduced[1:],
        torch.zeros(2, dtype=metric.dtype),
        atol=1e-14,
        rtol=0,
    )


def test_reduced_q_and_qt_remain_exact_adjoints():
    metric, charge = _authority()
    reduction = compile_coulomb_rank_reduction(
        metric, charge, relative_threshold=1e-8
    )
    matrix = torch.arange(20, dtype=metric.dtype).reshape(5, 4) / 17
    operator = ReducedAuxiliaryCoulombOperator(_DenseQ(matrix), reduction)
    coefficients = torch.linspace(
        -0.3, 0.7, reduction.reduced_rank, dtype=metric.dtype
    )
    density = torch.linspace(-0.4, 0.5, 5, dtype=metric.dtype)
    points = torch.empty(0)
    centers = torch.empty(0)
    left = torch.dot(operator.apply_Q(coefficients, centers, points), density)
    right = torch.dot(
        coefficients, operator.apply_QT(density, centers, points)
    )
    torch.testing.assert_close(left, right)


def test_atomwise_reduction_is_block_local_batched_and_charge_exact():
    dtype = torch.float64
    onsite = torch.tensor(
        [[2.0, 0.2, 0.0], [0.2, 0.9, 0.0], [0.0, 0.0, 1e-10]],
        dtype=dtype,
    )
    coupling = 0.03 * torch.eye(3, dtype=dtype)
    metric = torch.cat(
        (
            torch.cat((onsite, coupling), dim=1),
            torch.cat((coupling, onsite), dim=1),
        ),
        dim=0,
    )
    charge = torch.tensor([1.0, 0.2, 0.0, 1.0, 0.2, 0.0], dtype=dtype)
    ownership = torch.tensor([0, 0, 0, 1, 1, 1])
    atom_types = torch.tensor([6, 6])
    reduction = compile_atomwise_coulomb_rank_reduction(
        lambda vectors: vectors @ metric.mT,
        charge,
        ownership,
        atom_types,
        relative_threshold=1e-8,
    )
    assert isinstance(reduction, AtomwiseCoulombRankReduction)
    assert reduction.full_rank == 6
    assert reduction.reduced_rank == 4
    assert reduction.removed_modes == 2
    reduced = torch.linspace(-0.4, 0.7, 8, dtype=dtype).reshape(2, 4)
    torch.testing.assert_close(
        reduction.project(reduction.lift(reduced)), reduced
    )
    torch.testing.assert_close(
        reduction.project(charge), reduction.charge_reduced
    )
    # The block transform is fixed and does not introduce inter-atom support.
    first = reduction.lift(torch.tensor([1.0, -0.2, 0.0, 0.0], dtype=dtype))
    torch.testing.assert_close(first[3:], torch.zeros(3, dtype=dtype))


def test_atomwise_reduced_operator_preserves_q_qt_adjoint():
    dtype = torch.float64
    onsite = torch.diag(torch.tensor([2.0, 0.7, 1e-11], dtype=dtype))
    metric = torch.block_diag(onsite, onsite)
    charge = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=dtype)
    reduction = compile_atomwise_coulomb_rank_reduction(
        lambda vectors: vectors @ metric.mT,
        charge,
        torch.tensor([0, 0, 0, 1, 1, 1]),
        torch.tensor([8, 8]),
        relative_threshold=1e-8,
    )
    q = torch.arange(30, dtype=dtype).reshape(5, 6) / 23
    operator = ReducedAuxiliaryCoulombOperator(_DenseQ(q), reduction)
    coefficients = torch.linspace(-0.3, 0.5, 4, dtype=dtype)
    density = torch.linspace(0.2, 0.8, 5, dtype=dtype)
    left = torch.dot(operator.apply_Q(coefficients, None, None), density)
    right = torch.dot(
        coefficients, operator.apply_QT(density, None, None)
    )
    torch.testing.assert_close(left, right)


def test_exact_whole_domain_preconditioner_converges_in_one_iteration():
    metric, charge = _authority()
    # The exact-domain invariant is tested after the genuinely pruned weak
    # mode has been removed; inverting the intentionally 1e-9 control mode
    # would itself be the numerically unsafe behavior this reduction avoids.
    reduction = compile_coulomb_rank_reduction(
        metric, charge, relative_threshold=1e-8
    )
    metric = reduction.reduce_metric(metric)
    charge = reduction.charge_reduced
    target = torch.tensor(1.4, dtype=metric.dtype)
    preconditioner = exact_neutral_inverse_preconditioner(metric, charge)
    solver = ConstrainedCompactMetricSolver(
        lambda vector: metric @ vector,
        charge,
        target,
        preconditioner=preconditioner,
        tolerance=1e-11,
    )
    solution = solver(
        torch.linspace(0.2, 0.7, len(charge), dtype=metric.dtype)
    )
    assert solver.last_result is not None
    assert solver.last_result.iterations == 1
    assert float(solver.last_result.relative_residual) < 1e-10
    torch.testing.assert_close(torch.dot(charge, solution), target)


def test_reduced_metric_callable_matches_explicit_projection():
    metric, charge = _authority()
    reduction = compile_coulomb_rank_reduction(
        metric, charge, relative_threshold=1e-8
    )
    apply = reduced_metric_apply(lambda vector: metric @ vector, reduction)
    vector = torch.linspace(
        -0.2, 0.4, reduction.reduced_rank, dtype=metric.dtype
    )
    torch.testing.assert_close(
        apply(vector), reduction.reduce_metric(metric) @ vector
    )


def test_neutral_coordinate_solver_obeys_exact_domain_invariants():
    metric, charge = _authority()
    preconditioner, diagnostics = exact_neutral_coordinate_preconditioner(
        metric, charge
    )
    assert float(diagnostics.symmetry_error) < 1e-6
    assert float(diagnostics.minimum_eigenvalue) > 0.0
    assert float(diagnostics.inverse_identity_error) < 1e-6
    solver = NeutralCoordinateMetricSolver(
        lambda vector: metric @ vector,
        charge,
        1.3,
        reduced_preconditioner=preconditioner,
        tolerance=1e-8,
    )
    result = solver(torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=metric.dtype))
    assert solver.last_result is not None
    assert solver.last_result.iterations == 1
    assert float(solver.last_result.relative_residual) < 1e-8
    torch.testing.assert_close(torch.dot(charge, result), charge.new_tensor(1.3))

    weighted_solver = NeutralCoordinateMetricSolver(
        lambda vector: metric @ vector,
        charge,
        1.3,
        reduced_preconditioner=preconditioner,
        affine_inverse_weight=torch.tensor(
            [0.5, 2.0, 1.5, 0.8], dtype=metric.dtype
        ),
        tolerance=1e-8,
    )
    weighted = weighted_solver(
        torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=metric.dtype)
    )
    # The affine representative changes, but the converged constrained
    # variational solution does not.
    torch.testing.assert_close(weighted, result, atol=2e-7, rtol=2e-7)


def test_physical_relevance_exposes_inverse_metric_amplification():
    metric, charge = _authority()
    neutral = neutral_subspace_basis(charge)
    # Couple weakly in Euclidean norm but directly to the 1e-9 mode.
    rhs = 8e-4 * neutral[:, -1]
    relevance = physical_mode_relevance(metric, charge, rhs)
    weakest = torch.argmin(relevance.eigenvalues)
    assert float(relevance.absolute_coupling[0, weakest]) < 1e-3
    assert float(relevance.energy_fraction[0, weakest]) > 0.999
