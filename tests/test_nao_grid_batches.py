from __future__ import annotations

from dataclasses import replace

import pytest
import torch


from model.nao.compile_gaussian_basis import compile_gaussian_basis
from model.nao.block_matrix import BlockDiagonalAOMatrix
from model.nao.compact import (
    build_compact_shell_plan,
    compact_to_dense,
    derive_shell_cutoffs,
    eval_compact_gaussian,
    eval_compact_nao,
)
from model.nao.grid_batches import (
    PaddedLocalGridBatches,
    assemble_local_potential,
    assemble_local_potential_padded,
    accumulate_local_potential_blocks,
    build_local_grid_batches,
    build_padded_local_grid_batches,
    compile_padded_local_grid_topology,
    compile_padded_support_collocation_topology,
    compact_blocks_to_coo,
    contract_density_descriptors,
    contract_density_descriptor_groups_padded,
    contract_density_descriptors_padded,
    contract_projected_directions_padded,
    contract_local_potential_blocks_padded,
    materialize_padded_support_collocation,
    refresh_padded_local_grid_batches_,
)
from model.nao.grid_batches import (
    apply_local_potential_padded,
    build_component_padded_local_grid_batches,
    contract_density_first_jet_groups_padded,
    contract_orbital_values_padded,
    contract_orbitals_first_jet_padded,
    contract_density_padded,
    materialize_dense_ao_fields,
    materialize_direct_gaussian_support_collocation,
    contract_padded_local_grid_to_support,
    dense_ao_fields_from_padded,
    strip_padded_local_grid_payload,
)
from model.nao.compact import (
    compile_compact_gaussian_batch_plan,
    eval_compact_gaussian_batch_blocks,
)
from model.nao.periodic_grid_poisson import (
    _padded_periodic_plan_from_coo,
)
from model.pbe_operator.periodic_xc_grid import (
    _gaussian_batch_topology_blocks,
)


def test_periodic_padded_runtime_buckets_preserve_density_contraction(monkeypatch):
    """The bounded W32 scratch plan is algebraically the unbucketed plan."""

    generator = torch.Generator().manual_seed(20260817)
    point_count = 65 * 64
    nao = 4
    point = torch.arange(point_count).repeat_interleave(nao)
    ao = torch.arange(nao).repeat(point_count)
    value = torch.randn(len(point), dtype=torch.float64, generator=generator)
    gradient = torch.randn(
        len(point), 3, dtype=torch.float64, generator=generator
    )
    order = torch.randperm(point_count, generator=generator)
    bucketed = _padded_periodic_plan_from_coo(
        point=point,
        ao=ao,
        value=value,
        gradient=gradient,
        point_count=point_count,
        nao=nao,
        batch_size=64,
        point_order=order,
    )
    assert len(bucketed.density_buckets) == 2
    # The spatial root is deliberately metadata-only.  Reassemble a physical
    # maximum-width root solely as an independent algebraic authority.
    values = value.new_zeros(bucketed.values.shape)
    gradients = gradient.new_zeros(bucketed.gradients.shape)
    for leaf in bucketed.density_buckets:
        values[leaf.root_rows, :, : leaf.values.shape[-1]] = leaf.values
        gradients[leaf.root_rows, :, :, : leaf.values.shape[-1]] = leaf.gradients
    unbucketed = replace(
        bucketed,
        values=values,
        gradients=gradients,
        density_buckets=(),
    )
    raw = torch.randn(2, nao, nao, dtype=torch.float64, generator=generator)
    density = 0.5 * (raw + raw.mT)
    authority = contract_density_first_jet_groups_padded(density, unbucketed)
    # Exercise the consumer-side safety valve independently of the topology
    # builder.  The tiny limit forces every stored width leaf to be split into
    # one-batch views while preserving the exact physical contraction.
    monkeypatch.setenv("NAO_LOCAL_DENSITY_BUCKET_SCRATCH_MIB", "0.000001")
    candidate = contract_density_first_jet_groups_padded(density, bucketed)
    for left, right in zip(candidate, authority, strict=True):
        torch.testing.assert_close(left, right, atol=5.0e-14, rtol=5.0e-14)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_periodic_runtime_buckets_accumulate_one_triton_fock_matrix(monkeypatch):
    """Bucketed inference accumulates exactly once into the global AO matrix."""

    generator = torch.Generator(device="cuda").manual_seed(20260817)
    point_count = 65 * 64
    nao = 4
    point = torch.arange(point_count, device="cuda").repeat_interleave(nao)
    ao = torch.arange(nao, device="cuda").repeat(point_count)
    value = torch.randn(
        len(point), device="cuda", dtype=torch.float32, generator=generator
    )
    gradient = torch.randn(
        len(point), 3, device="cuda", dtype=torch.float32, generator=generator
    )
    bucketed = _padded_periodic_plan_from_coo(
        point=point,
        ao=ao,
        value=value,
        gradient=gradient,
        point_count=point_count,
        nao=nao,
        batch_size=64,
        point_order=torch.randperm(
            point_count, device="cuda", generator=generator
        ),
    )
    assert len(bucketed.density_buckets) == 2
    values = value.new_zeros(bucketed.values.shape)
    gradients = gradient.new_zeros(bucketed.gradients.shape)
    for leaf in bucketed.density_buckets:
        values[leaf.root_rows, :, : leaf.values.shape[-1]] = leaf.values
        gradients[leaf.root_rows, :, :, : leaf.values.shape[-1]] = leaf.gradients
    unbucketed = replace(
        bucketed,
        values=values,
        gradients=gradients,
        density_buckets=(),
    )
    weights = torch.randn(
        point_count, device="cuda", dtype=torch.float32, generator=generator
    )
    scalar = torch.randn(
        point_count, device="cuda", dtype=torch.float32, generator=generator
    )
    field_gradient = torch.randn(
        point_count, 3, device="cuda", dtype=torch.float32, generator=generator
    )
    tau = torch.randn(
        point_count, device="cuda", dtype=torch.float32, generator=generator
    )
    authority = assemble_local_potential_padded(
        unbucketed,
        weights,
        scalar,
        gradient_field=field_gradient,
        tau_field=tau,
        accumulation_backend="triton",
    )
    monkeypatch.setenv("NAO_LOCAL_FOCK_BUCKET_SCRATCH_MIB", "0.000001")
    monkeypatch.setenv("NAO_FUSED_LOCAL_FOCK", "1")
    candidate = assemble_local_potential_padded(
        bucketed,
        weights,
        scalar,
        gradient_field=field_gradient,
        tau_field=tau,
        accumulation_backend="triton",
    )
    torch.testing.assert_close(candidate, authority, atol=2.0e-3, rtol=2.0e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_periodic_runtime_buckets_fuse_density_first_jet(monkeypatch):
    """The fused inference kernel matches the eager local first jet."""

    generator = torch.Generator(device="cuda").manual_seed(20260821)
    point_count = 65 * 16
    nao = 7
    point = torch.arange(point_count, device="cuda").repeat_interleave(nao)
    ao = torch.arange(nao, device="cuda").repeat(point_count)
    value = torch.randn(
        len(point), device="cuda", dtype=torch.float32, generator=generator
    )
    gradient = torch.randn(
        len(point), 3, device="cuda", dtype=torch.float32, generator=generator
    )
    bucketed = _padded_periodic_plan_from_coo(
        point=point,
        ao=ao,
        value=value,
        gradient=gradient,
        point_count=point_count,
        nao=nao,
        batch_size=16,
        point_order=torch.randperm(
            point_count, device="cuda", generator=generator
        ),
    )
    raw = torch.randn(
        2, nao, nao, device="cuda", dtype=torch.float32, generator=generator
    )
    densities = 0.5 * (raw + raw.mT)
    with torch.no_grad():
        authority = contract_density_first_jet_groups_padded(
            densities, bucketed
        )
        monkeypatch.setenv("NAO_FUSED_LOCAL_DENSITY", "1")
        candidate = contract_density_first_jet_groups_padded(
            densities, bucketed
        )
    for left, right in zip(candidate, authority, strict=True):
        torch.testing.assert_close(left, right, atol=2.0e-4, rtol=2.0e-5)


def test_stripped_topology_template_does_not_retain_field_storage():
    """Live-frame caches keep payload shapes, not a previous AO allocation."""

    values = torch.randn(7, 11, 13, dtype=torch.float64, requires_grad=True)
    gradients = torch.randn(
        7, 11, 3, 13, dtype=torch.float64, requires_grad=True
    )
    plan = PaddedLocalGridBatches(
        points=torch.arange(77).reshape(7, 11),
        point_mask=torch.ones(7, 11, dtype=torch.bool),
        ao_indices=torch.arange(13).expand(7, -1),
        ao_mask=torch.ones(7, 13, dtype=torch.bool),
        values=values,
        gradients=gradients,
        point_count=77,
        nao=13,
        batch_size=11,
    )
    stripped = strip_padded_local_grid_payload(plan)
    assert stripped.values.shape == values.shape
    assert stripped.gradients.shape == gradients.shape
    assert stripped.values.untyped_storage().nbytes() == values.element_size()
    assert stripped.gradients.untyped_storage().nbytes() == gradients.element_size()
    assert stripped.values.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()
    assert (
        stripped.gradients.untyped_storage().data_ptr()
        != gradients.untyped_storage().data_ptr()
    )


def test_local_potential_action_matches_assembled_symmetric_fock():
    generator = torch.Generator().manual_seed(20260822)
    dtype = torch.float64
    plan = PaddedLocalGridBatches(
        points=torch.tensor([[0, 1, 2], [3, 4, 0]]),
        point_mask=torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
        ao_indices=torch.tensor([[0, 2, 3], [1, 3, 4]]),
        ao_mask=torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
        values=torch.randn(2, 3, 3, dtype=dtype, generator=generator),
        gradients=torch.randn(
            2, 3, 3, 3, dtype=dtype, generator=generator
        ),
        point_count=5,
        nao=5,
        batch_size=3,
    )
    weights = torch.randn(5, dtype=dtype, generator=generator)
    scalar = torch.randn(5, dtype=dtype, generator=generator)
    gradient = torch.randn(5, 3, dtype=dtype, generator=generator)
    coefficients = torch.randn(5, 2, dtype=dtype, generator=generator)
    matrix = assemble_local_potential_padded(
        plan,
        weights,
        scalar,
        gradient_field=gradient,
    )
    action = apply_local_potential_padded(
        plan,
        weights,
        scalar,
        coefficients,
        gradient_field=gradient,
    )
    torch.testing.assert_close(action, matrix @ coefficients)


def test_local_orbital_first_jet_matches_dense_padded_fields():
    generator = torch.Generator().manual_seed(20260823)
    dtype = torch.float64
    plan = PaddedLocalGridBatches(
        points=torch.tensor([[0, 1, 2], [3, 4, 0]]),
        point_mask=torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
        ao_indices=torch.tensor([[0, 2, 3], [1, 3, 4]]),
        ao_mask=torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
        values=torch.randn(2, 3, 3, dtype=dtype, generator=generator),
        gradients=torch.randn(
            2, 3, 3, 3, dtype=dtype, generator=generator
        ),
        point_count=5,
        nao=5,
        batch_size=3,
    )
    coefficients = torch.randn(5, 4, dtype=dtype, generator=generator)
    values, gradients = contract_orbitals_first_jet_padded(
        coefficients, plan
    )
    values_only = contract_orbital_values_padded(coefficients, plan)
    dense_values, dense_gradients = dense_ao_fields_from_padded(plan)
    torch.testing.assert_close(values, dense_values @ coefficients)
    torch.testing.assert_close(values_only, values)
    torch.testing.assert_close(
        gradients,
        torch.einsum("pxa,ai->pxi", dense_gradients, coefficients),
    )


def test_arbitrary_component_matrix_matches_dense_tile_contractions():
    """Tile physics must not assume equal, contiguous molecular blocks."""

    dtype = torch.float64
    generator = torch.Generator().manual_seed(811)
    indices = (torch.tensor([0, 2]), torch.tensor([1, 3, 4]))
    dense = torch.zeros(5, 5, dtype=dtype)
    for index in indices:
        local = torch.randn(
            len(index), len(index), generator=generator, dtype=dtype
        )
        local = 0.5 * (local + local.mT)
        dense[index[:, None], index[None, :]] = local
    block = BlockDiagonalAOMatrix.from_dense(
        dense, indices, check_cross_blocks=True
    )
    plan = PaddedLocalGridBatches(
        points=torch.tensor([[0, 1], [2, 3]]),
        point_mask=torch.ones(2, 2, dtype=torch.bool),
        ao_indices=torch.tensor([[0, 2, 0], [1, 3, 4]]),
        ao_mask=torch.tensor([[True, True, False], [True, True, True]]),
        values=torch.randn(2, 2, 3, generator=generator, dtype=dtype),
        gradients=torch.randn(
            2, 2, 3, 3, generator=generator, dtype=dtype
        ),
        point_count=4,
        nao=5,
        batch_size=2,
    )
    dense_rho = contract_density_padded(dense, plan)
    block_rho = contract_density_padded(block, plan)
    torch.testing.assert_close(block_rho, dense_rho)
    dense_fields = contract_density_descriptors_padded(dense, plan)
    block_fields = contract_density_descriptors_padded(block, plan)
    for candidate, reference in zip(block_fields, dense_fields, strict=True):
        torch.testing.assert_close(candidate, reference)

    weights = torch.rand(4, generator=generator, dtype=dtype)
    potential = torch.randn(4, generator=generator, dtype=dtype)
    dense_fock = assemble_local_potential_padded(plan, weights, potential)
    block_fock = assemble_local_potential_padded(
        plan, weights, potential, block_partition=block
    )
    assert isinstance(block_fock, BlockDiagonalAOMatrix)
    torch.testing.assert_close(block_fock.to_dense(), dense_fock)


def test_mixed_component_tile_routes_each_ao_pair_to_its_block():
    """A padded tile may contain points/AOs from several compact components."""

    dtype = torch.float64
    generator = torch.Generator().manual_seed(812)
    indices = (torch.tensor([0, 2]), torch.tensor([1, 3, 4]))
    dense = torch.zeros(5, 5, dtype=dtype)
    for index in indices:
        local = torch.randn(
            len(index), len(index), generator=generator, dtype=dtype
        )
        dense[index[:, None], index[None, :]] = 0.5 * (local + local.mT)
    block = BlockDiagonalAOMatrix.from_dense(
        dense, indices, check_cross_blocks=True
    )
    values = torch.randn(1, 4, 5, generator=generator, dtype=dtype)
    gradients = torch.randn(1, 4, 3, 5, generator=generator, dtype=dtype)
    # The first two points belong to component zero and the last two to one.
    # Their union is deliberately represented by one wide padded tile.
    values[:, :2, 2:] = 0.0
    gradients[:, :2, :, 2:] = 0.0
    values[:, 2:, :2] = 0.0
    gradients[:, 2:, :, :2] = 0.0
    plan = PaddedLocalGridBatches(
        points=torch.tensor([[0, 1, 2, 3]]),
        point_mask=torch.ones(1, 4, dtype=torch.bool),
        ao_indices=torch.tensor([[0, 2, 1, 3, 4]]),
        ao_mask=torch.ones(1, 5, dtype=torch.bool),
        values=values,
        gradients=gradients,
        point_count=4,
        nao=5,
        batch_size=4,
    )
    for candidate, reference in zip(
        contract_density_descriptors_padded(block, plan),
        contract_density_descriptors_padded(dense, plan),
        strict=True,
    ):
        torch.testing.assert_close(candidate, reference)
    weights = torch.rand(4, generator=generator, dtype=dtype)
    scalar = torch.randn(4, generator=generator, dtype=dtype)
    vector = torch.randn(4, 3, generator=generator, dtype=dtype)
    tau = torch.randn(4, generator=generator, dtype=dtype)
    dense_fock = assemble_local_potential_padded(
        plan,
        weights,
        scalar,
        gradient_field=vector,
        tau_field=tau,
    )
    block_fock = assemble_local_potential_padded(
        plan,
        weights,
        scalar,
        gradient_field=vector,
        tau_field=tau,
        block_partition=block,
    )
    torch.testing.assert_close(block_fock.to_dense(), dense_fock)


def test_component_padded_plan_matches_global_plan_for_separated_molecules():
    pytest.importorskip("pyscf")
    from pyscf import gto
    from model.grids.ao import extract_basis

    molecule = gto.M(
        atom=(
            "O 0 0 0; H 0 0 1.4; H 0 1.2 -0.3; "
            "O 20 0 0; H 20 0 1.4; H 20 1.2 -0.3"
        ),
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    basis = extract_basis(molecule, dtype=torch.float64)
    centers = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(192)
    parent = torch.randint(6, (128,), generator=generator)
    points = centers[parent] + torch.randn(
        128, 3, generator=generator, dtype=torch.float64
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1e-9, maximum_radius=8.0
    )
    shell_plan = build_compact_shell_plan(
        basis, centers, points, cutoffs, widths
    )
    blocks = eval_compact_gaussian(
        basis, centers, points, shell_plan, want_gradient=True
    )
    global_plan = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=16
    )
    component_plan, _ = build_component_padded_local_grid_batches(
        basis,
        centers,
        points,
        parent,
        cutoffs,
        widths,
        ((0, 1, 2), (3, 4, 5)),
        batch_size=16,
        want_gradient=True,
    )
    spilled_component_plan, _ = build_component_padded_local_grid_batches(
        basis,
        centers,
        points,
        parent,
        cutoffs,
        widths,
        ((0, 1, 2), (3, 4, 5)),
        batch_size=16,
        want_gradient=True,
        offload_to_cpu=True,
    )
    streamed_component_plan, streamed_shell_plans = (
        build_component_padded_local_grid_batches(
            basis,
            centers,
            points,
            parent,
            cutoffs,
            widths,
            ((0, 1, 2), (3, 4, 5)),
            batch_size=16,
            want_gradient=True,
            construction_point_chunk_size=17,
        )
    )
    assert len(streamed_shell_plans) > 2
    density = torch.randn(
        basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    density = 0.5 * (density + density.mT)
    torch.testing.assert_close(
        contract_density_padded(density, component_plan),
        contract_density_padded(density, global_plan),
        atol=2e-12,
        rtol=2e-12,
    )
    torch.testing.assert_close(
        contract_density_padded(density, spilled_component_plan),
        contract_density_padded(density, global_plan),
        atol=2e-12,
        rtol=2e-12,
    )
    torch.testing.assert_close(
        contract_density_padded(density, streamed_component_plan),
        contract_density_padded(density, global_plan),
        atol=2e-12,
        rtol=2e-12,
    )
    weights = torch.rand(128, generator=generator, dtype=torch.float64)
    field = torch.randn(128, generator=generator, dtype=torch.float64)
    torch.testing.assert_close(
        assemble_local_potential_padded(component_plan, weights, field),
        assemble_local_potential_padded(global_plan, weights, field),
        atol=2e-12,
        rtol=2e-12,
    )
    torch.testing.assert_close(
        assemble_local_potential_padded(
            streamed_component_plan, weights, field
        ),
        assemble_local_potential_padded(global_plan, weights, field),
        atol=2e-12,
        rtol=2e-12,
    )


def test_compact_gaussian_recovers_dense_gaussian_at_infinite_support():
    """The compact AO operator has the dense Gaussian cutoff limit exactly."""

    pytest.importorskip("pyscf")
    from pyscf import gto
    from model.grids.ao import eval_ao_and_grad, extract_basis

    molecule = gto.M(
        atom="O 0 0 0; H 0 0 1.4; H 0 1.2 -0.3",
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    basis = extract_basis(molecule, dtype=torch.float64)
    centers = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(20260807)
    parent = torch.randint(3, (96,), generator=generator)
    points = centers[parent] + 3.0 * torch.randn(
        96, 3, generator=generator, dtype=torch.float64
    )
    # Put every sampled point strictly inside the flat part of every shell's
    # C2 support envelope.  This is the finite-domain realization of taking
    # the shell cutoffs to infinity: the envelope and its derivatives are
    # exactly (1,0,0), so only the parent Gaussian remains.
    maximum_distance = torch.cdist(points, centers).max()
    cutoffs = torch.full(
        (len(basis.shells),),
        float(maximum_distance + 2.0),
        dtype=torch.float64,
    )
    widths = torch.full_like(cutoffs, 0.4)
    plan = build_compact_shell_plan(
        basis, centers, points, cutoffs, widths
    )
    blocks = eval_compact_gaussian(
        basis, centers, points, plan, want_gradient=True
    )
    compact_values, compact_gradients = compact_to_dense(
        basis, blocks, len(points)
    )
    gaussian_values, gaussian_gradients = eval_ao_and_grad(
        basis, centers, points
    )
    torch.testing.assert_close(
        compact_values, gaussian_values, atol=2e-13, rtol=2e-12
    )
    torch.testing.assert_close(
        compact_gradients, gaussian_gradients, atol=3e-13, rtol=3e-12
    )


@pytest.fixture(scope="module")
def local_water():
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
    generator = torch.Generator().manual_seed(444)
    points = atoms[torch.randint(3, (96,), generator=generator)] + 2.0 * torch.randn(
        96, 3, generator=generator, dtype=torch.float64
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-9, maximum_radius=15.0
    )
    support = build_compact_shell_plan(
        basis, atoms, points, cutoffs, widths
    )
    blocks = eval_compact_nao(compiled, atoms, points, support)
    batches = build_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    return basis, blocks, batches, points


def test_local_density_descriptors_match_dense_contraction(local_water):
    basis, blocks, batches, _points = local_water
    values, gradients = compact_to_dense(
        basis, blocks, batches.point_count
    )
    generator = torch.Generator().manual_seed(91)
    raw = torch.randn(
        basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    density = 0.5 * (raw + raw.T)
    rho, rho_gradient, tau = contract_density_descriptors(density, batches)
    projected = values @ density
    dense_rho = (projected * values).sum(-1)
    dense_gradient = 2.0 * torch.einsum(
        "pa,xpa->px", projected, gradients
    )
    dense_tau = 0.5 * sum(
        ((gradients[axis] @ density) * gradients[axis]).sum(-1)
        for axis in range(3)
    )
    torch.testing.assert_close(rho, dense_rho, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        rho_gradient, dense_gradient, atol=2e-12, rtol=2e-12
    )
    torch.testing.assert_close(tau, dense_tau, atol=2e-12, rtol=2e-12)


def test_local_potential_is_descriptor_adjoint(local_water):
    basis, _blocks, batches, _points = local_water
    generator = torch.Generator().manual_seed(413)
    raw = torch.randn(
        basis.nao,
        basis.nao,
        generator=generator,
        dtype=torch.float64,
        requires_grad=True,
    )
    density = 0.5 * (raw + raw.T)
    weights = torch.rand(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    scalar = torch.randn(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    gradient = torch.randn(
        batches.point_count, 3, generator=generator, dtype=torch.float64
    )
    tau_field = torch.randn(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    rho, rho_gradient, tau = contract_density_descriptors(density, batches)
    energy = (
        weights
        * (
            scalar * rho
            + (gradient * rho_gradient).sum(-1)
            + tau_field * tau
        )
    ).sum()
    (autograd_matrix,) = torch.autograd.grad(energy, raw)
    analytic = assemble_local_potential(
        batches,
        weights,
        scalar,
        gradient_field=gradient,
        tau_field=tau_field,
    )
    torch.testing.assert_close(
        analytic, autograd_matrix, atol=3e-11, rtol=3e-11
    )


def test_spatial_batch_order_does_not_change_descriptors(local_water):
    basis, blocks, batches, points = local_water
    plain = build_local_grid_batches(
        basis, blocks, points, batch_size=17, spatial_sort=False
    )
    density = torch.eye(basis.nao, dtype=torch.float64)
    spatial_values = contract_density_descriptors(density, batches)
    plain_values = contract_density_descriptors(density, plain)
    for left, right in zip(spatial_values, plain_values, strict=True):
        torch.testing.assert_close(left, right, atol=2e-12, rtol=2e-12)


def test_padded_batches_match_list_batches_and_adjoint(local_water):
    basis, blocks, batches, points = local_water
    padded = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    generator = torch.Generator().manual_seed(81)
    raw = torch.randn(
        basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    density = 0.5 * (raw + raw.T)
    reference = contract_density_descriptors(density, batches)
    candidate = contract_density_descriptors_padded(density, padded)
    for left, right in zip(candidate, reference, strict=True):
        torch.testing.assert_close(left, right, atol=2e-12, rtol=2e-12)
    weights = torch.rand(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    scalar = torch.randn(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    gradient = torch.randn(
        batches.point_count, 3, generator=generator, dtype=torch.float64
    )
    tau = torch.randn(
        batches.point_count, generator=generator, dtype=torch.float64
    )
    reference_matrix = assemble_local_potential(
        batches,
        weights,
        scalar,
        gradient_field=gradient,
        tau_field=tau,
    )
    candidate_matrix = assemble_local_potential_padded(
        padded,
        weights,
        scalar,
        gradient_field=gradient,
        tau_field=tau,
    )
    torch.testing.assert_close(
        candidate_matrix, reference_matrix, atol=3e-11, rtol=3e-11
    )


def test_persistent_bucket_refresh_matches_constructed_payload(local_water):
    basis, blocks, _batches, points = local_water
    reference = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    assert reference.density_buckets
    topology = compile_padded_local_grid_topology(basis, blocks, reference)
    candidate = refresh_padded_local_grid_batches_(basis, blocks, topology)
    assert candidate.values.data_ptr() == topology.template.values.data_ptr()
    for actual, expected in zip(
        candidate.density_buckets,
        reference.density_buckets,
        strict=True,
    ):
        torch.testing.assert_close(actual.values, expected.values)
        torch.testing.assert_close(actual.gradients, expected.gradients)


def test_direct_support_collocation_matches_parent_then_contract(
    local_water, monkeypatch
):
    """The fused support boundary removes parent storage, not algebra."""

    basis, blocks, _batches, points = local_water
    parent = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    parent_topology = compile_padded_local_grid_topology(
        basis, blocks, parent
    )
    generator = torch.Generator().manual_seed(20260821)
    support_rank = max(2, basis.nao // 2)
    pattern = torch.rand(
        basis.nao, support_rank, generator=generator
    ) < 0.35
    # Every source and support function participates while retaining a sparse
    # structure representative of atom-local learned support functions.
    pattern[torch.arange(basis.nao), torch.arange(basis.nao) % support_rank] = True
    pattern[torch.arange(support_rank) % basis.nao, torch.arange(support_rank)] = True
    coefficients = (
        torch.randn(
            basis.nao,
            support_rank,
            generator=generator,
            dtype=torch.float64,
        )
        * pattern
    ).requires_grad_(True)
    authority = contract_padded_local_grid_to_support(parent, coefficients)
    topology = compile_padded_support_collocation_topology(
        basis, blocks, parent_topology, coefficients
    )
    candidate = materialize_padded_support_collocation(
        blocks, coefficients, topology
    )
    authority_value, authority_gradient = dense_ao_fields_from_padded(authority)
    candidate_value, candidate_gradient = dense_ao_fields_from_padded(candidate)
    torch.testing.assert_close(candidate_value, authority_value)
    torch.testing.assert_close(candidate_gradient, authority_gradient)

    # A materialized direct-support topology has a shape-only descriptor root
    # and physical bucket leaves.  The recurring SCF fast-root heuristic must
    # never mistake that zero-stride template for a coalesced AO payload.
    monkeypatch.setenv("NAO_COALESCED_DENSITY_SCRATCH_MIB", "64")
    density = torch.randn(
        support_rank,
        support_rank,
        generator=generator,
        dtype=torch.float64,
    )
    density = 0.5 * (density + density.mT)
    candidate_density, candidate_density_gradient = (
        contract_density_first_jet_groups_padded(density[None], candidate)
    )
    projected = candidate_value @ density
    dense_density = torch.sum(projected * candidate_value, dim=-1)
    dense_density_gradient = 2.0 * torch.einsum(
        "pa,pxa->px", projected, candidate_gradient
    )
    torch.testing.assert_close(candidate_density[0], dense_density)
    torch.testing.assert_close(
        candidate_density_gradient[0], dense_density_gradient
    )

    value_weight = torch.randn(
        candidate_value.shape, generator=generator, dtype=torch.float64
    )
    gradient_weight = torch.randn(
        candidate_gradient.shape, generator=generator, dtype=torch.float64
    )
    authority_scalar = (
        authority_value * value_weight
    ).sum() + (authority_gradient * gradient_weight).sum()
    candidate_scalar = (
        candidate_value * value_weight
    ).sum() + (candidate_gradient * gradient_weight).sum()
    authority_gradient_coefficient = torch.autograd.grad(
        authority_scalar, coefficients, retain_graph=True
    )[0]
    candidate_gradient_coefficient = torch.autograd.grad(
        candidate_scalar, coefficients
    )[0]
    torch.testing.assert_close(
        candidate_gradient_coefficient[pattern],
        authority_gradient_coefficient[pattern],
    )
    assert torch.count_nonzero(candidate_gradient_coefficient[~pattern]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_direct_gaussian_support_collocation_skips_parent_payload():
    """Fused Gaussian/support evaluation matches the two-stage authority."""

    pytest.importorskip("pyscf")
    from pyscf import gto
    from model.grids.ao import extract_basis

    device = torch.device("cuda")
    molecule = gto.M(
        atom="O 0 0 0; H 0 0 1.4; H 0 1.2 -0.3",
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    basis = extract_basis(molecule, dtype=torch.float64, device=device)
    atoms = torch.as_tensor(
        molecule.atom_coords(), dtype=torch.float64, device=device
    )
    generator = torch.Generator(device=device).manual_seed(20260821)
    points = atoms[
        torch.randint(3, (96,), generator=generator, device=device)
    ] + 2.0 * torch.randn(
        96, 3, generator=generator, dtype=torch.float64, device=device
    )
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-9, maximum_radius=15.0
    )
    shell_plan = build_compact_shell_plan(
        basis, atoms, points, cutoffs, widths
    )
    batch_plan = compile_compact_gaussian_batch_plan(basis, (shell_plan,))
    blocks = eval_compact_gaussian_batch_blocks(
        basis,
        atoms[None],
        points[None],
        (shell_plan,),
        batch_plan=batch_plan,
    )[0]
    parent = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    parent_topology = compile_padded_local_grid_topology(
        basis, blocks, parent
    )
    support_rank = max(2, basis.nao // 2)
    pattern = torch.rand(
        basis.nao, support_rank, generator=generator, device=device
    ) < 0.35
    pattern[
        torch.arange(basis.nao, device=device),
        torch.arange(basis.nao, device=device) % support_rank,
    ] = True
    coefficients = torch.randn(
        basis.nao,
        support_rank,
        generator=generator,
        dtype=torch.float64,
        device=device,
    ) * pattern
    topology = compile_padded_support_collocation_topology(
        basis, blocks, parent_topology, coefficients
    )
    authority = materialize_padded_support_collocation(
        blocks, coefficients, topology
    )
    candidate = materialize_direct_gaussian_support_collocation(
        points[None],
        atoms[None],
        batch_plan,
        cutoffs,
        widths,
        coefficients.detach(),
        topology,
    )
    authority_value, authority_gradient = dense_ao_fields_from_padded(authority)
    candidate_value, candidate_gradient = dense_ao_fields_from_padded(candidate)
    torch.testing.assert_close(
        candidate_value.double(), authority_value, atol=2.0e-5, rtol=3.0e-5
    )
    torch.testing.assert_close(
        candidate_gradient.double(),
        authority_gradient,
        atol=4.0e-5,
        rtol=5.0e-5,
    )

    # A skin rebuild must be able to compile the identical direct destination
    # map from integer shell metadata alone.  No parent-AO value is required.
    topology_blocks = _gaussian_batch_topology_blocks(
        batch_plan, dtype=torch.float32
    )
    point, ao, value, gradient = compact_blocks_to_coo(
        basis, topology_blocks
    )
    topology_parent = _padded_periodic_plan_from_coo(
        point=point,
        ao=ao,
        value=value,
        gradient=gradient,
        point_count=len(points),
        nao=basis.nao,
        batch_size=13,
    )
    topology_parent_map = compile_padded_local_grid_topology(
        basis, topology_blocks, topology_parent
    )
    topology_only = compile_padded_support_collocation_topology(
        basis, topology_blocks, topology_parent_map, coefficients
    )
    topology_candidate = materialize_direct_gaussian_support_collocation(
        points[None],
        atoms[None],
        batch_plan,
        cutoffs,
        widths,
        coefficients.detach(),
        topology_only,
    )
    topology_value, topology_gradient = dense_ao_fields_from_padded(
        topology_candidate
    )
    torch.testing.assert_close(
        topology_value.double(), authority_value, atol=2.0e-5, rtol=3.0e-5
    )
    torch.testing.assert_close(
        topology_gradient.double(),
        authority_gradient,
        atol=4.0e-5,
        rtol=5.0e-5,
    )

    # Cached W32 preparation batches several spatial chunks/images in one
    # Gaussian plan.  A chunk-local support topology then addresses its rows
    # through a per-shape pair offset.  Certify that boundary independently.
    doubled_plan = compile_compact_gaussian_batch_plan(
        basis, (shell_plan, shell_plan)
    )
    doubled_blocks = eval_compact_gaussian_batch_blocks(
        basis,
        atoms[None].expand(2, -1, -1),
        points[None].expand(2, -1, -1),
        (shell_plan, shell_plan),
        batch_plan=doubled_plan,
    )
    second_authority = materialize_padded_support_collocation(
        doubled_blocks[1], coefficients, topology
    )
    second_candidate = materialize_direct_gaussian_support_collocation(
        points[None].expand(2, -1, -1),
        atoms[None].expand(2, -1, -1),
        doubled_plan,
        cutoffs,
        widths,
        coefficients.detach(),
        topology,
        group_pair_offsets=tuple(
            int(group.counts[0]) for group in doubled_plan.groups
        ),
    )
    second_authority_value, second_authority_gradient = (
        dense_ao_fields_from_padded(second_authority)
    )
    second_candidate_value, second_candidate_gradient = (
        dense_ao_fields_from_padded(second_candidate)
    )
    torch.testing.assert_close(
        second_candidate_value.double(),
        second_authority_value,
        atol=2.0e-5,
        rtol=3.0e-5,
    )
    torch.testing.assert_close(
        second_candidate_gradient.double(),
        second_authority_gradient,
        atol=4.0e-5,
        rtol=5.0e-5,
    )


def test_grouped_padded_density_descriptors_match_independent(local_water):
    basis, blocks, _batches, points = local_water
    padded = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    generator = torch.Generator().manual_seed(618)
    raw = torch.randn(
        3, basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    densities = 0.5 * (raw + raw.transpose(1, 2))
    grouped = contract_density_descriptor_groups_padded(densities, padded)
    references = [
        contract_density_descriptors_padded(density, padded)
        for density in densities
    ]
    for component, reference_components in zip(
        grouped, zip(*references, strict=True), strict=True
    ):
        reference = torch.stack(tuple(reference_components))
        torch.testing.assert_close(component, reference, atol=2e-12, rtol=2e-12)


def test_local_density_first_jet_and_mixed_reverse_match_dense(local_water):
    """Certify the complete local density derivative, not only its primal."""

    basis, blocks, _batches, points = local_water
    padded_with_buckets = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    # One unbucketed padded plan makes values/gradients explicit transform
    # inputs.  Production may bucket the same algebra by active width.
    padded = replace(padded_with_buckets, density_buckets=())
    generator = torch.Generator().manual_seed(20260804)
    raw = torch.randn(
        2, basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    density = 0.5 * (raw + raw.transpose(1, 2))
    density_tangent = torch.randn(
        density.shape, generator=generator, dtype=density.dtype
    )
    density_tangent = 0.5 * (
        density_tangent + density_tangent.transpose(1, 2)
    )
    values = padded.values.detach().clone()
    gradients = padded.gradients.detach().clone()
    values_tangent = torch.randn(
        values.shape, generator=generator, dtype=values.dtype
    )
    gradients_tangent = torch.randn(
        gradients.shape, generator=generator, dtype=gradients.dtype
    )

    def local(local_density, local_values, local_gradients):
        plan = replace(
            padded, values=local_values, gradients=local_gradients
        )
        return contract_density_descriptor_groups_padded(local_density, plan)

    def dense(local_density, local_values, local_gradients):
        plan = replace(
            padded, values=local_values, gradients=local_gradients
        )
        ao, ao_gradient = materialize_dense_ao_fields(plan)
        rows = []
        for spin_density in local_density:
            projected = ao @ spin_density
            rows.append(
                (
                    (projected * ao).sum(-1),
                    2.0
                    * torch.einsum(
                        "ga,gxa->gx", projected, ao_gradient
                    ),
                    0.5
                    * torch.einsum(
                        "gxa,ab,gxb->g",
                        ao_gradient,
                        spin_density,
                        ao_gradient,
                    ),
                )
            )
        return tuple(
            torch.stack(component)
            for component in zip(*rows, strict=True)
        )

    primals = (density, values, gradients)
    tangents = (density_tangent, values_tangent, gradients_tangent)
    local_value, local_tangent = torch.func.jvp(local, primals, tangents)
    dense_value, dense_tangent = torch.func.jvp(dense, primals, tangents)
    for candidate, reference in zip(local_value, dense_value, strict=True):
        torch.testing.assert_close(candidate, reference, atol=2e-11, rtol=2e-11)
    for candidate, reference in zip(local_tangent, dense_tangent, strict=True):
        torch.testing.assert_close(candidate, reference, atol=3e-10, rtol=3e-10)

    primal_bars = tuple(torch.randn_like(value) for value in dense_value)
    tangent_bars = tuple(torch.randn_like(value) for value in dense_tangent)

    def mixed_scalar(function, *inputs):
        primal, tangent = torch.func.jvp(function, inputs, tangents)
        return sum(
            (value * bar).sum()
            for value, bar in zip(primal, primal_bars, strict=True)
        ) + sum(
            (value * bar).sum()
            for value, bar in zip(tangent, tangent_bars, strict=True)
        )

    local_inputs = tuple(value.clone().requires_grad_(True) for value in primals)
    dense_inputs = tuple(value.clone().requires_grad_(True) for value in primals)
    local_bars = torch.autograd.grad(mixed_scalar(local, *local_inputs), local_inputs)
    dense_bars = torch.autograd.grad(mixed_scalar(dense, *dense_inputs), dense_inputs)
    for candidate, reference in zip(local_bars, dense_bars, strict=True):
        torch.testing.assert_close(candidate, reference, atol=2e-9, rtol=2e-9)


def test_projected_directions_remain_inside_local_tiles(local_water):
    basis, blocks, _batches, points = local_water
    padded = build_padded_local_grid_batches(
        basis, blocks, points, batch_size=13
    )
    values, gradients = compact_to_dense(basis, blocks, len(points))
    generator = torch.Generator().manual_seed(812)
    left = torch.randn(
        basis.nao, 5, generator=generator, dtype=torch.float64
    )
    right = torch.randn(
        basis.nao, 7, generator=generator, dtype=torch.float64
    )
    coordinate_base = torch.randn(
        5, 7, generator=generator, dtype=torch.float64
    )
    coordinate = coordinate_base.clone().requires_grad_(True)
    reference_coordinate = coordinate_base.clone().requires_grad_(True)
    density, gradient, kinetic = contract_projected_directions_padded(
        [(coordinate, left, right)], padded
    )
    left_value = values @ left
    right_value = values @ right
    left_gradient = torch.einsum("xgn,ni->xgi", gradients, left)
    right_gradient = torch.einsum("xgn,ni->xgi", gradients, right)
    reference_density = torch.einsum(
        "gi,ij,gj->g", left_value, reference_coordinate, right_value
    )
    reference_gradient = torch.einsum(
        "xgi,ij,gj->xg", left_gradient, reference_coordinate, right_value
    ) + torch.einsum(
        "gi,ij,xgj->xg", left_value, reference_coordinate, right_gradient
    )
    reference_kinetic = 0.5 * torch.einsum(
        "xgi,ij,xgj->g", left_gradient, reference_coordinate, right_gradient
    )
    torch.testing.assert_close(density, reference_density)
    torch.testing.assert_close(gradient, reference_gradient)
    torch.testing.assert_close(kinetic, reference_kinetic)
    probes = (
        torch.randn(len(points), generator=generator, dtype=torch.float64),
        torch.randn(3, len(points), generator=generator, dtype=torch.float64),
        torch.randn(len(points), generator=generator, dtype=torch.float64),
    )
    candidate_scalar = (
        density @ probes[0]
        + (gradient * probes[1]).sum()
        + kinetic @ probes[2]
    )
    reference_scalar = (
        reference_density @ probes[0]
        + (reference_gradient * probes[1]).sum()
        + reference_kinetic @ probes[2]
    )
    (candidate_bar,) = torch.autograd.grad(candidate_scalar, coordinate)
    (reference_bar,) = torch.autograd.grad(
        reference_scalar, reference_coordinate
    )
    torch.testing.assert_close(candidate_bar, reference_bar)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_block_accumulation_matches_torch(local_water):
    basis, blocks, _batches, points = local_water
    # Re-evaluate the already compiled blocks on CUDA without changing their
    # numerical values.
    cuda_blocks = type(blocks)(
        tuple(value.cuda().float() for value in blocks.values),
        tuple(value.cuda().float() for value in blocks.gradients),
        tuple(value.cuda() for value in blocks.pair_points),
        tuple(value.cuda() for value in blocks.pair_shells),
    )
    padded = build_padded_local_grid_batches(
        basis,
        cuda_blocks,
        points.cuda().float(),
        batch_size=16,
    )
    generator = torch.Generator(device="cuda").manual_seed(77)
    weights = torch.rand(
        padded.point_count, generator=generator, device="cuda"
    )
    scalar = torch.randn(
        padded.point_count, generator=generator, device="cuda"
    )
    local = contract_local_potential_blocks_padded(
        padded, weights, scalar
    )
    reference = accumulate_local_potential_blocks(
        padded, local, backend="torch"
    )
    candidate = accumulate_local_potential_blocks(
        padded, local, backend="triton"
    )
    torch.testing.assert_close(candidate, reference, atol=2e-5, rtol=2e-5)
