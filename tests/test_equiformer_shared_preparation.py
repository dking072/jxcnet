from __future__ import annotations

import torch

from model.pbe_operator.hub_spoke_grid import EquiformerV3HubAdapter


def test_deterministic_edge_sum_is_exact_and_higher_order_composable(
    monkeypatch,
) -> None:
    monkeypatch.setenv("NAO_EQUIFORMER_DETERMINISTIC_REDUCTIONS", "1")
    # Constructing the adapter loads the pinned upstream module under its
    # ordinary package name.
    _tiny_adapter(11)
    from experimental.models.equiformer_v3.utils import (
        deterministic_group_sum,
    )

    index = torch.tensor([0, 0, 2, 3, 3, 3], dtype=torch.long)
    values = torch.randn(6, 4, requires_grad=True)
    reduced = deterministic_group_sum(values, index, 5)
    repeated = deterministic_group_sum(values, index, 5)
    torch.testing.assert_close(repeated, reduced, rtol=0.0, atol=0.0)
    assert torch.count_nonzero(reduced[1]) == 0
    assert torch.count_nonzero(reduced[4]) == 0

    first = torch.autograd.grad(
        reduced.square().sum(), values, create_graph=True
    )[0]
    second = torch.autograd.grad(first.sum(), values)[0]
    assert torch.isfinite(first).all()
    assert torch.isfinite(second).all()


def _tiny_adapter(seed: int) -> EquiformerV3HubAdapter:
    torch.manual_seed(seed)
    return EquiformerV3HubAdapter(
        source_root="third_party/equiformer_v3",
        cutoff_angstrom=3.0,
        average_neighbors=2.0,
        l_max=2,
        m_max=2,
        num_layers=2,
        num_channels=4,
        num_radial_basis=8,
        attn_hidden_channels=4,
        num_heads=1,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=8,
        edge_channels=4,
    )


def test_cartesian_wigner_shared_cache_is_separate_and_reused():
    authority=_tiny_adapter(70).double()
    cartesian=_tiny_adapter(72).double()
    cartesian.load_state_dict(authority.state_dict())
    cartesian.model.so3_rotation.cartesian_wigner=True
    numbers=torch.tensor([8,1,1])
    positions=torch.tensor([[[0.,0.,0.],[0.,1.4,0.],[-.4,1.2,.1]]],dtype=torch.float64)
    _,preparation=authority.hub_features_and_preparation_batch(positions,numbers)
    ordinary=cartesian.hub_features_batch(positions,numbers)
    reused=cartesian.hub_features_batch(positions,numbers,shared_preparation=preparation)
    for expected,actual in zip(ordinary,reused):
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    wigner_keys=[k for k in preparation.edge_cache if k[0]=='wigner']
    assert len(wigner_keys)==2
    before=len(preparation.edge_cache)
    cartesian.hub_features_batch(positions,numbers,shared_preparation=preparation)
    assert len(preparation.edge_cache)==before


def test_cartesian_encoder_is_insensitive_to_differentiable_transverse_gauge(monkeypatch):
    """Changing the arbitrary edge-frame angle must not inject a force."""
    from e3nn import o3
    adapter=_tiny_adapter(478).double()
    adapter.model.so3_rotation.cartesian_wigner=True
    import experimental.models.equiformer_v3.equiformer_v3 as backend
    original=backend.init_edge_rot_mat
    numbers=torch.tensor([8,1,1])
    positions=torch.tensor([[[0.,0.,0.],[1.2,.3,.9],[-.4,1.2,.1]]],dtype=torch.float64)
    def evaluate():
        r=positions.clone().requires_grad_()
        features,edges=adapter.hub_features_and_edges_batch(r,numbers)
        scalar=sum(value.square().sum() for value in features)+edges.square().sum()
        derivative=torch.autograd.grad(scalar,r)[0]
        return scalar.detach(),derivative
    energy,gradient=evaluate()
    for angle in (.37,1.12,2.5):
        def rotated(v,**kwargs):
            rotation=original(v,**kwargs)
            # Local y is the edge direction. The gauge depends on geometry,
            # so a missing cancellation would also contaminate dE/dR.
            phase=v.new_tensor(angle)+.1*v.sum(-1)
            return o3.matrix_y(phase)@rotation
        with monkeypatch.context() as context:
            context.setattr(backend,'init_edge_rot_mat',rotated)
            actual_energy,actual_gradient=evaluate()
        torch.testing.assert_close(actual_energy,energy,atol=1e-8,rtol=0.)
        torch.testing.assert_close(actual_gradient,gradient,atol=1e-8,rtol=0.)


def test_periodic_edge_mean_membership_is_c2_at_graph_cutoff(
    monkeypatch,
) -> None:
    """A new zero-envelope periodic image must not rescale old images."""

    adapter = _tiny_adapter(13)
    cutoff = adapter.cutoff_angstrom

    # Preserve the checkpoint's historical integer-image mean unless the
    # conservative periodic inference path explicitly enables the fix.
    distance = torch.tensor([cutoff - 0.1], dtype=torch.float64)
    torch.testing.assert_close(
        adapter._edge_multiplicity_weights(distance),
        torch.ones_like(distance),
    )

    monkeypatch.setenv("NAO_EQUIFORMER_CONTINUOUS_EDGE_MEAN", "1")
    boundary = torch.tensor(
        [cutoff], dtype=torch.float64, requires_grad=True
    )
    membership = adapter._edge_multiplicity_weights(boundary)
    (first,) = torch.autograd.grad(
        membership.sum(), boundary, create_graph=True
    )
    (second,) = torch.autograd.grad(first.sum(), boundary)
    torch.testing.assert_close(membership, torch.zeros_like(membership))
    torch.testing.assert_close(first, torch.zeros_like(first))
    torch.testing.assert_close(second, torch.zeros_like(second))

    # Model a persistent image with scalar one and an entering image whose
    # already-applied Equiformer envelope also vanishes at the cutoff.  The
    # continuous denominator must approach the one-image value smoothly.
    just_inside = torch.tensor(
        [cutoff - 1.0e-4], dtype=torch.float64, requires_grad=True
    )
    weight = adapter._edge_multiplicity_weights(just_inside)
    aggregate = (1.0 + 2.0 * weight) / (1.0 + weight)
    (aggregate_first,) = torch.autograd.grad(
        aggregate.sum(), just_inside, create_graph=True
    )
    (aggregate_second,) = torch.autograd.grad(
        aggregate_first.sum(), just_inside
    )
    torch.testing.assert_close(
        aggregate, torch.ones_like(aggregate), rtol=0.0, atol=1.0e-9
    )
    assert aggregate_first.abs().max() < 3.0e-6
    assert aggregate_second.abs().max() < 0.1


def test_shared_equiformer_preparation_preserves_features_edges_and_force() -> None:
    authority = _tiny_adapter(17)
    shared = _tiny_adapter(23)
    shared.load_state_dict(authority.state_dict())
    numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.2, 0.0]]],
        requires_grad=True,
    )
    shared_positions = positions.detach().clone().requires_grad_(True)

    features, edges = authority.hub_features_and_edges_batch(
        positions, numbers
    )
    loss = sum(value.square().sum() for value in features) + edges.square().sum()
    (force_authority,) = torch.autograd.grad(loss, positions)

    preparation = shared.prepare_shared_batch(shared_positions, numbers)
    shared_features, shared_edges = shared.hub_features_and_edges_batch(
        shared_positions,
        numbers,
        shared_preparation=preparation,
    )
    shared_loss = sum(
        value.square().sum() for value in shared_features
    ) + shared_edges.square().sum()
    (force_shared,) = torch.autograd.grad(shared_loss, shared_positions)

    assert len(preparation.edge_cache) == 3
    for predicted, expected in zip(shared_features, features, strict=True):
        torch.testing.assert_close(predicted, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(shared_edges, edges, rtol=0.0, atol=0.0)
    torch.testing.assert_close(force_shared, force_authority, rtol=0.0, atol=0.0)


def test_shared_equiformer_preparation_requires_matching_cutoff() -> None:
    source = _tiny_adapter(31)
    target = _tiny_adapter(37)
    target.cutoff_angstrom = 2.5
    numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.2, 0.0]]]
    )
    preparation = source.prepare_shared_batch(positions, numbers)
    try:
        target.hub_features_batch(
            positions,
            numbers,
            shared_preparation=preparation,
        )
    except ValueError as error:
        assert "identical cutoffs" in str(error)
    else:
        raise AssertionError("mismatched cutoff accepted a shared edge graph")


def test_shared_preparation_does_not_replace_consumer_atom_labels() -> None:
    """Pseudopotential grid labels must not leak into sibling encoders."""

    producer = _tiny_adapter(47)
    consumer = _tiny_adapter(53)
    consumer.load_state_dict(producer.state_dict())
    grid_numbers = torch.tensor([6, 1, 1])
    physical_numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.2, 0.0]]]
    )

    preparation = producer.prepare_shared_batch(positions, grid_numbers)
    expected = consumer.hub_features_batch(positions, physical_numbers)
    reused = consumer.hub_features_batch(
        positions,
        physical_numbers,
        shared_preparation=preparation,
    )
    producer_features = producer.hub_features_batch(positions, grid_numbers)

    for predicted, authority in zip(reused, expected, strict=True):
        torch.testing.assert_close(predicted, authority, rtol=0.0, atol=0.0)
    assert any(
        not torch.equal(predicted, source)
        for predicted, source in zip(reused, producer_features, strict=True)
    )


def test_authority_feature_export_is_exact_and_reusable() -> None:
    authority = _tiny_adapter(41)
    consumer = _tiny_adapter(43)
    consumer.load_state_dict(authority.state_dict())
    numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.2, 0.0]]],
        requires_grad=True,
    )
    ordinary_positions = positions.detach().clone().requires_grad_(True)

    ordinary = authority.hub_features_batch(ordinary_positions, numbers)
    ordinary_loss = sum(value.square().sum() for value in ordinary)
    (ordinary_gradient,) = torch.autograd.grad(
        ordinary_loss, ordinary_positions
    )

    exported, preparation = authority.hub_features_and_preparation_batch(
        positions, numbers
    )
    exported_loss = sum(value.square().sum() for value in exported)
    (exported_gradient,) = torch.autograd.grad(exported_loss, positions)
    reused = consumer.hub_features_batch(
        positions.detach(), numbers, shared_preparation=preparation
    )

    assert len(preparation.edge_cache) == 3
    for predicted, expected in zip(exported, ordinary, strict=True):
        torch.testing.assert_close(predicted, expected, rtol=0.0, atol=0.0)
    for predicted, expected in zip(reused, exported, strict=True):
        torch.testing.assert_close(predicted, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        exported_gradient, ordinary_gradient, rtol=0.0, atol=0.0
    )


def test_saved_tensor_audit_attributes_block_storage_without_tensor_copies(
    monkeypatch,
) -> None:
    monkeypatch.setenv("NAO_EQUIFORMER_SAVED_TENSOR_AUDIT", "1")
    monkeypatch.delenv("NAO_EQUIFORMER_CHECKPOINT_BLOCKS", raising=False)   # test-suite/common/env.sh sets it
    adapter = _tiny_adapter(59)
    numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.2, 0.0]]],
        requires_grad=True,
    )
    features = adapter.hub_features_batch(positions, numbers)
    torch.autograd.grad(sum(value.square().sum() for value in features), positions)

    audit = adapter.last_saved_tensor_audit
    assert audit["logical_saved_bytes"] > 0
    assert audit["unique_storage_bytes"] > 0
    assert "block_0" in audit["groups"]
    assert "block_1" in audit["groups"]
    assert audit["groups"]["block_0"]["top_shapes"]
