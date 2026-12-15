import torch

from model.pbe_operator.hub_spoke_grid import EquiformerV3HubAdapter
from model.pbe_operator.bounded_equiformer import bound_equiformer_blocks


def test_official_trunk_complete_mixed_gradient():
    torch.manual_seed(7)
    adapter = EquiformerV3HubAdapter(
        source_root='third_party/equiformer_v3', cutoff_angstrom=3., average_neighbors=2.,
        l_max=2, m_max=2, num_layers=2, num_channels=4, num_radial_basis=8,
        attn_hidden_channels=4, num_heads=1, attn_alpha_channels=2,
        attn_value_channels=2, ffn_hidden_channels=8, edge_channels=4)
    numbers = torch.tensor([8, 1, 1])
    r0 = torch.tensor([[[0., 0., 0.], [1.4, .1, .2], [-.4, 1.2, -.1]]])
    parameters = tuple(p for p in adapter.parameters() if p.requires_grad)

    def evaluate():
        r = r0.clone().requires_grad_()
        features, edges = adapter.hub_features_and_edges_batch(r, numbers)
        energy = sum(v.square().sum() for v in features) + edges.square().sum()
        force = torch.autograd.grad(energy, r, create_graph=True)[0]
        loss = force.square().mean() + .1*energy
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        flat = torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                          for p, g in zip(parameters, gradients, strict=True)])
        return energy.detach(), force.detach(), flat

    expected = evaluate()
    original_state = {k: v.clone() for k, v in adapter.state_dict().items()}
    keys = set(adapter.state_dict())
    assert bound_equiformer_blocks(adapter) == 2
    assert set(adapter.state_dict()) == keys
    adapter.load_state_dict(original_state, strict=True)
    actual = evaluate()
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=2e-4, rtol=2e-4)
    assert torch.nn.functional.cosine_similarity(actual[-1], expected[-1], dim=0) > .999999
