"""Strict model/loss contract for the native-CDF aspirin -> QM9 port."""

import numpy as np
import pytest
import torch

from scripts.qm9_cs_contract import accepted_contract, teacher_errors, BOHR_ANG, MEV_PER_HA


def test_quotient_eigenline_removes_sign_failure_without_changing_angular_rule():
    from e3nn import o3
    from model.pbe_operator.hub_spoke_grid import (
        AtomwiseFeatureL1L2Frame, proper_octahedral_rotations,
    )
    head = AtomwiseFeatureL1L2Frame(2, 2, 1, eigenline_gauge="projector-column").double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    # The second vector cancels exactly; the transverse tensor is resolved.
    vector = torch.tensor([[[1., 0., 0.], [1., 0., 0.]]], dtype=torch.float64)
    direction = torch.tensor([[[0., 0., 1.]]], dtype=torch.float64)
    def frame(v, d):
        return head(scalar, v, o3.spherical_harmonics(
            2, d, normalize=True, normalization="component"))[0]
    original = frame(vector, direction)
    group = proper_octahedral_rotations(dtype=torch.float64)
    torch.manual_seed(70)
    for _ in range(20):
        rotation = o3.rand_matrix(dtype=torch.float64)
        rotated = frame(vector @ rotation.T, direction @ rotation.T)
        relative = (rotation @ original).mT @ rotated
        residual = (relative[:, None] - group[None]).square().sum((-1, -2)).sqrt().min()
        assert residual < 1e-10
    # Axial degeneracy is NOT repaired by inventing a laboratory direction.
    with pytest.raises(RuntimeError, match="tensor=1"):
        frame(vector, vector[:, :1])


def test_absolute_frame_guard_rejects_normalized_roundoff_as_a_physical_axis():
    from e3nn import o3
    from model.pbe_operator.hub_spoke_grid import AtomwiseFeatureL1L2Frame
    head = AtomwiseFeatureL1L2Frame(2, 2, 1, eigenline_gauge="projector-column",
                                   absolute_strength_floor=1e-5).double()
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    vector = torch.tensor([[[1., 0., 0.], [1., 0., 0.]]], dtype=torch.float64)
    tensor = o3.spherical_harmonics(2, torch.tensor([[[0., 0., 1.]]], dtype=torch.float64),
                                   normalize=True, normalization="component")
    head(scalar, vector, tensor)
    with pytest.raises(RuntimeError, match="principal=1"):
        head(scalar, 1e-8*vector, tensor)
    with pytest.raises(RuntimeError, match="tensor=1"):
        head(scalar, vector, 1e-8*tensor)


def test_quotient_frame_scalar_first_and_second_derivatives_rotate():
    from e3nn import o3
    from model.pbe_operator.hub_spoke_grid import AtomwiseFeatureL1L2Frame
    from pyscf.dft.LebedevGrid import MakeAngularGrid
    head = AtomwiseFeatureL1L2Frame(2, 2, 1, eigenline_gauge="projector-column").double()
    angular = torch.tensor(MakeAngularGrid(50), dtype=torch.float64)
    scalar = torch.zeros(1, 2, 1, dtype=torch.float64)
    def energy(x):
        vector = x[0][None, None].expand(1, 2, 3)
        tensor = o3.spherical_harmonics(2, x[1][None, None], normalize=True,
                                      normalization="component")
        frame = head(scalar, vector, tensor)[0][0]
        points = angular[:, :3] @ frame.T
        return (angular[:, 3] * torch.exp(-((points - x[2])**2).sum(-1))).sum()
    x = torch.tensor([[.9, .3, .5], [.1, .8, -.3], [.3, .4, .9]],
                     dtype=torch.float64, requires_grad=True)
    rotation = o3.rand_matrix(dtype=torch.float64)
    rotated = (x.detach() @ rotation.T).requires_grad_()
    e, er = energy(x), energy(rotated)
    g = torch.autograd.grad(e, x, create_graph=True)[0]
    gr = torch.autograd.grad(er, rotated, create_graph=True)[0]
    torch.testing.assert_close(e, er, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gr, g @ rotation.T, atol=1e-11, rtol=1e-11)
    tangent = torch.randn_like(x)
    hv = torch.autograd.grad((g * tangent).sum(), x)[0]
    hvr = torch.autograd.grad((gr * (tangent @ rotation.T)).sum(), rotated)[0]
    torch.testing.assert_close(hvr, hv @ rotation.T, atol=1e-10, rtol=1e-10)


def test_restricted_thc_matches_two_spin_scalar_operator_force_and_training_gradient():
    from model.hybrid.learned_thc_exchange import AtomLocalDualTHCContext
    torch.manual_seed(35)
    chart = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    blocks = torch.randn(3, 3, 3, dtype=torch.float64, requires_grad=True)
    blocks = .5*(blocks+blocks.mT)
    density = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    pairs = torch.triu_indices(2, 2)
    ctx = AtomLocalDualTHCContext(chart, blocks, *pairs)
    two_spin = ctx.energy(.5*density, .5*density)
    restricted = 2*ctx._single_operator_energy(.5*density, operator=False)[0]
    torch.testing.assert_close(restricted, two_spin, atol=1e-12, rtol=1e-12)
    inputs = (density, chart, blocks)
    first = torch.autograd.grad(restricted, inputs, create_graph=True, retain_graph=True)
    reference = torch.autograd.grad(two_spin, inputs, create_graph=True, retain_graph=True)
    for a, b in zip(first, reference):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)
    a = torch.autograd.grad(sum(v.square().sum() for v in first), inputs, retain_graph=True)
    b = torch.autograd.grad(sum(v.square().sum() for v in reference), inputs)
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-11)
    explicit_energy, explicit_operator = ctx._single_operator_energy(.5*density, operator=True)
    reference_operator = torch.autograd.grad(2*explicit_energy, density, create_graph=True,
                                             retain_graph=True)[0]
    torch.testing.assert_close(explicit_operator, reference_operator, atol=1e-11, rtol=1e-11)
    a = torch.autograd.grad(explicit_operator.square().sum(), inputs, retain_graph=True)
    b = torch.autograd.grad(reference_operator.square().sum(), inputs)
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-11)


def test_encoder_is_rebuilt_from_checkpoint_not_a_same_lmax_shorthand():
    from scripts.qm9_cs_contract import GRID_ARCHITECTURE, load_architecture, native_grid_arguments
    payload = load_architecture(GRID_ARCHITECTURE)
    options = native_grid_arguments("unused", "cpu").backbone_options
    for name, source in (("num_layers", "equiformer_v3_layers"),
                         ("num_heads", "equiformer_v3_attention_heads"),
                         ("num_radial_basis", "equiformer_v3_radial_channels"),
                         ("ffn_hidden_channels", "equiformer_v3_ffn_hidden_channels"),
                         ("edge_channels", "equiformer_v3_edge_channels")):
        assert options[name] == payload["args"][source]


def test_old_four_shell_probe_is_not_accepted_primary():
    payload = dict(contract=dict(radial_shells=4), configuration={})
    with pytest.raises(ValueError, match="radial_shells"):
        accepted_contract(payload)


def test_transport_uses_full_teacher_density_and_preserves_operator_gradient():
    p = np.diag([2., 0.])
    data = dict(p_alpha=p/2, p_beta=p/2, mo_coeff=np.eye(2), mo_occ=np.array([2., 0.]))
    operator = torch.eye(2, dtype=torch.float64, requires_grad=True)
    ip = torch.ones(3, 2, 2, dtype=torch.float64)
    errors = teacher_errors(operator, torch.zeros(1, 3), data, ip, torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(errors["force_mev_per_ang"],
                               torch.full((1, 3), -4. * MEV_PER_HA / BOHR_ANG, dtype=torch.float64))
    gradient = torch.autograd.grad(errors["force_mev_per_ang"].sum(), operator)[0]
    assert gradient[0, 0] != 0
    assert gradient[1, 1] == 0


