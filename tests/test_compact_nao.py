from __future__ import annotations

import pytest
import torch

from model.nao.compile_gaussian_basis import compile_gaussian_basis
from model.nao.compact import (
    build_compact_shell_plan,
    compact_checksum,
    compact_value_checksum,
    compact_to_dense,
    derive_shell_cutoffs,
    eval_compact_gaussian,
    eval_compact_nao,
    eval_compact_nao_batch_dense,
    eval_compact_values_fused_vjp,
    locality_statistics,
    shell_cutoff_errors,
    smooth_compact_envelope,
)
from model.nao.compact import (
    build_shell_invariant_compact_plan,
    eval_compact_gaussian_batch_blocks,
    eval_compact_gaussian_batch_dense,
)


def test_compact_envelope_is_c2_at_support_boundary():
    radius = torch.tensor([2.0, 2.5, 3.0], dtype=torch.float64, requires_grad=True)
    value, first = smooth_compact_envelope(
        radius, torch.tensor(3.0), torch.tensor(1.0)
    )
    torch.testing.assert_close(
        value, torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(first[[0, 2]], torch.zeros(2, dtype=torch.float64))
    derivative = torch.autograd.grad(value.sum(), radius, create_graph=True)[0]
    torch.testing.assert_close(derivative, first)
    second = torch.autograd.grad(derivative.sum(), radius)[0]
    torch.testing.assert_close(second[[0, 2]], torch.zeros(2, dtype=torch.float64))


@pytest.fixture(scope="module")
def compact_water():
    pytest.importorskip("pyscf")
    from pyscf import gto
    from model.grids.ao import extract_basis

    molecule = gto.M(
        atom="O 0 0 0; H 0 0 1.4; H 0 1.2 -0.3",
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    basis = extract_basis(molecule, dtype=torch.float64)
    compiled = compile_gaussian_basis(
        basis, spacing=0.001, maximum_radius=18.0, compact_only=True
    )
    atoms = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(912)
    points = atoms[torch.randint(3, (160,), generator=generator)] + 2.0 * torch.randn(
        160, 3, generator=generator, dtype=torch.float64
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-8, maximum_radius=12.0
    )
    plan = build_compact_shell_plan(basis, atoms, points, cutoffs, widths)
    return basis, compiled, atoms, points, plan


def test_compact_nao_matches_compact_gaussian(compact_water):
    basis, compiled, atoms, points, plan = compact_water
    gaussian = eval_compact_gaussian(basis, atoms, points, plan)
    numerical = eval_compact_nao(compiled, atoms, points, plan)
    for reference, actual in zip(gaussian.values, numerical.values, strict=True):
        torch.testing.assert_close(actual, reference, atol=3e-12, rtol=3e-11)
    for reference, actual in zip(gaussian.gradients, numerical.gradients, strict=True):
        torch.testing.assert_close(actual, reference, atol=3e-10, rtol=3e-10)
    dense, dense_gradient = compact_to_dense(
        basis, gaussian, plan.point_count
    )
    assert dense.shape == (plan.point_count, basis.nao)
    assert dense_gradient.shape == (3, plan.point_count, basis.nao)


def test_shell_invariant_plan_is_exact_and_direction_permutation_invariant(
    compact_water,
):
    basis, _compiled, atoms, _points, _plan = compact_water
    directions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=atoms.dtype,
    )
    radii = torch.tensor([0.4, 1.3], dtype=atoms.dtype)
    owners = torch.arange(len(atoms)).repeat_interleave(
        len(directions) * len(radii)
    )
    offsets = (
        directions[:, None, :] * radii[None, :, None]
    ).reshape(-1, 3).repeat(len(atoms), 1)
    points = atoms.index_select(0, owners) + offsets
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-8, maximum_radius=12.0
    )
    exact = build_compact_shell_plan(
        basis, atoms, points, cutoffs, widths
    )
    shell = build_shell_invariant_compact_plan(
        basis, atoms, points, owners, cutoffs, widths
    )
    for exact_shell, exact_point, candidate_shell, candidate_point in zip(
        exact.group_pair_shell,
        exact.group_pair_point,
        shell.group_pair_shell,
        shell.group_pair_point,
        strict=True,
    ):
        exact_pairs = set(zip(exact_shell.tolist(), exact_point.tolist()))
        candidate_pairs = set(
            zip(candidate_shell.tolist(), candidate_point.tolist())
        )
        assert exact_pairs <= candidate_pairs

    exact_dense = compact_to_dense(
        basis, eval_compact_gaussian(basis, atoms, points, exact), len(points)
    )
    shell_dense = compact_to_dense(
        basis, eval_compact_gaussian(basis, atoms, points, shell), len(points)
    )
    for actual, expected in zip(shell_dense, exact_dense, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    permutation = torch.tensor([2, 0, 3, 1])
    permuted_offsets = (
        directions.index_select(0, permutation)[:, None, :]
        * radii[None, :, None]
    ).reshape(-1, 3).repeat(len(atoms), 1)
    permuted_points = atoms.index_select(0, owners) + permuted_offsets
    permuted = build_shell_invariant_compact_plan(
        basis, atoms, permuted_points, owners, cutoffs, widths
    )
    for reference, actual in zip(
        shell.group_pair_shell + shell.group_pair_point,
        permuted.group_pair_shell + permuted.group_pair_point,
        strict=True,
    ):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_compact_nao_batched_dense_matches_frame_loop(compact_water):
    basis, compiled, atoms, points, plan = compact_water
    shifted_atoms = atoms + torch.tensor(
        [0.01, -0.02, 0.03], dtype=atoms.dtype
    )
    shifted_points = points + torch.tensor(
        [-0.02, 0.01, 0.015], dtype=points.dtype
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-8, maximum_radius=12.0
    )
    shifted_plan = build_compact_shell_plan(
        basis, shifted_atoms, shifted_points, cutoffs, widths
    )
    batched_atoms = torch.stack((atoms, shifted_atoms)).requires_grad_(True)
    batched_points = torch.stack((points, shifted_points)).requires_grad_(True)
    values, gradients = eval_compact_nao_batch_dense(
        compiled, batched_atoms, batched_points, (plan, shifted_plan)
    )
    reference = [
        compact_to_dense(
            basis,
            eval_compact_nao(compiled, frame_atoms, frame_points, frame_plan),
            len(frame_points),
        )
        for frame_atoms, frame_points, frame_plan in zip(
            batched_atoms, batched_points, (plan, shifted_plan), strict=True
        )
    ]
    torch.testing.assert_close(values, torch.stack([row[0] for row in reference]))
    torch.testing.assert_close(
        gradients, torch.stack([row[1] for row in reference])
    )
    batched_bar = torch.autograd.grad(
        values.square().sum() + gradients.square().sum(),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    reference_bar = torch.autograd.grad(
        sum(row[0].square().sum() + row[1].square().sum() for row in reference),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    for actual, expected in zip(batched_bar, reference_bar, strict=True):
        torch.testing.assert_close(actual, expected)


def test_compact_gaussian_batched_dense_matches_frame_loop(compact_water):
    basis, _compiled, atoms, points, plan = compact_water
    shifted_atoms = atoms + torch.tensor(
        [0.01, -0.02, 0.03], dtype=atoms.dtype
    )
    shifted_points = points + torch.tensor(
        [-0.02, 0.01, 0.015], dtype=points.dtype
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-8, maximum_radius=12.0
    )
    shifted_plan = build_compact_shell_plan(
        basis, shifted_atoms, shifted_points, cutoffs, widths
    )
    batched_atoms = torch.stack((atoms, shifted_atoms)).requires_grad_(True)
    batched_points = torch.stack((points, shifted_points)).requires_grad_(True)
    values, gradients = eval_compact_gaussian_batch_dense(
        basis, batched_atoms, batched_points, (plan, shifted_plan)
    )
    reference = [
        compact_to_dense(
            basis,
            eval_compact_gaussian(basis, frame_atoms, frame_points, frame_plan),
            len(frame_points),
        )
        for frame_atoms, frame_points, frame_plan in zip(
            batched_atoms, batched_points, (plan, shifted_plan), strict=True
        )
    ]
    torch.testing.assert_close(values, torch.stack([row[0] for row in reference]))
    torch.testing.assert_close(
        gradients, torch.stack([row[1] for row in reference])
    )
    batched_bar = torch.autograd.grad(
        values.square().sum() + gradients.square().sum(),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    reference_bar = torch.autograd.grad(
        sum(row[0].square().sum() + row[1].square().sum() for row in reference),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    for actual, expected in zip(batched_bar, reference_bar, strict=True):
        torch.testing.assert_close(actual, expected)


def test_compact_gaussian_batched_blocks_match_frame_loop(compact_water):
    basis, _compiled, atoms, points, plan = compact_water
    shifted_atoms = atoms + torch.tensor([0.01, -0.02, 0.03], dtype=atoms.dtype)
    shifted_points = points + torch.tensor([-0.02, 0.01, 0.015], dtype=points.dtype)
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-8, maximum_radius=12.0
    )
    shifted_plan = build_compact_shell_plan(
        basis, shifted_atoms, shifted_points, cutoffs, widths
    )
    batched_atoms = torch.stack((atoms, shifted_atoms)).requires_grad_(True)
    batched_points = torch.stack((points, shifted_points)).requires_grad_(True)
    actual_blocks = eval_compact_gaussian_batch_blocks(
        basis, batched_atoms, batched_points, (plan, shifted_plan)
    )
    actual = [
        compact_to_dense(basis, blocks, len(points)) for blocks in actual_blocks
    ]
    expected = [
        compact_to_dense(
            basis,
            eval_compact_gaussian(basis, frame_atoms, frame_points, frame_plan),
            len(frame_points),
        )
        for frame_atoms, frame_points, frame_plan in zip(
            batched_atoms, batched_points, (plan, shifted_plan), strict=True
        )
    ]
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value[0], reference[0])
        torch.testing.assert_close(value[1], reference[1])
    actual_bar = torch.autograd.grad(
        sum(row[0].square().sum() + row[1].square().sum() for row in actual),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    expected_bar = torch.autograd.grad(
        sum(row[0].square().sum() + row[1].square().sum() for row in expected),
        (batched_atoms, batched_points),
        create_graph=True,
    )
    for value, reference in zip(actual_bar, expected_bar, strict=True):
        torch.testing.assert_close(value, reference)



def test_compact_coordinate_vjp_matches(compact_water):
    basis, compiled, atoms, points, plan = compact_water
    gaussian_points = points.clone().requires_grad_(True)
    nao_points = points.clone().requires_grad_(True)
    gaussian = compact_checksum(
        eval_compact_gaussian(basis, atoms, gaussian_points, plan)
    )
    numerical = compact_checksum(
        eval_compact_nao(compiled, atoms, nao_points, plan)
    )
    gaussian_vjp = torch.autograd.grad(gaussian, gaussian_points)[0]
    numerical_vjp = torch.autograd.grad(numerical, nao_points)[0]
    torch.testing.assert_close(numerical_vjp, gaussian_vjp, atol=2e-9, rtol=2e-9)
    fused_points = points.clone().requires_grad_(True)
    fused = compact_value_checksum(
        eval_compact_values_fused_vjp(
            compiled,
            atoms,
            fused_points,
            plan,
            backend="nao",
        )
    )
    fused_vjp = torch.autograd.grad(fused, fused_points)[0]
    # Compare with the same value-only objective rather than the AO+gradient
    # checksum used above.
    reference_points = points.clone().requires_grad_(True)
    reference_value = compact_value_checksum(
        eval_compact_nao(
            compiled,
            atoms,
            reference_points,
            plan,
            want_gradient=False,
        )
    )
    reference_vjp = torch.autograd.grad(reference_value, reference_points)[0]
    torch.testing.assert_close(fused_vjp, reference_vjp, atol=2e-9, rtol=2e-9)


def test_locality_statistics_are_consistent(compact_water):
    basis, _compiled, _atoms, _points, plan = compact_water
    statistics = locality_statistics(basis, plan)
    assert 0 < statistics["point_shell_fraction"] <= 1
    assert 0 < statistics["point_ao_fraction"] <= 1
    assert 0 < statistics["point_ao_pair_fraction"] <= 1
    assert statistics["point_ao_pair_fraction"] <= statistics["point_ao_fraction"]
    errors = shell_cutoff_errors(
        basis, plan.cutoffs, plan.switch_widths, maximum_radius=16.0
    )
    assert torch.isfinite(errors["relative_self_norm"]).all()
    assert torch.isfinite(errors["relative_self_kinetic"]).all()
