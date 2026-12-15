import itertools

import pytest
import torch

from model.pbe_operator.periodic_smooth_becke import (
    image_offsets, radial_switch, radius_domain, smooth_periodic_becke,
)
from model.pbe_operator.periodic_xc_grid import (
    periodic_becke_parent_weights, periodic_becke_parent_weights_batch,
)


def fixture():
    p = torch.tensor([[0., .1, .2], [.2, -.1, .3]], dtype=torch.float64)
    c = torch.tensor([[.9, .2, .1], [-1.1, -.3, .1], [.2, 2.5, -.1], [2.8, .1, -.3]], dtype=p.dtype)
    parent = torch.tensor([0, 1])
    a = torch.tensor([[0., .03, -.04, .01], [-.03, 0., .02, -.01],
                      [.04, -.02, 0., .02], [-.01, .01, -.02, 0.]], dtype=p.dtype)
    return p, c, parent, torch.eye(3, dtype=p.dtype)*12, a


def weights(p, c, parent, cell, a, **kwargs):
    return smooth_periodic_becke(p, c, parent, cell, a, inner=2., outer=3., **kwargs)[0]


def test_switch_has_zero_first_three_derivatives_at_both_ends():
    r = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)
    v = radial_switch(r, 2., 3.)
    torch.testing.assert_close(v, torch.tensor([1., 0.], dtype=r.dtype), atol=0, rtol=0)
    for _ in range(3):
        v = torch.autograd.grad(v.sum(), r, create_graph=True)[0]
        torch.testing.assert_close(v, torch.zeros_like(v), atol=1e-12, rtol=0)


@pytest.mark.parametrize('tile,block,skin', [(1, 1, 0.), (2, 3, .5), (20, 12, 1.)])
def test_value_vjp_mixed_and_seed_transpose_match_uncheckpointed(tile, block, skin):
    p, c, parent, cell, a = fixture()
    def run(custom):
        point = p.clone().requires_grad_()
        center = c.clone().requires_grad_()
        seed = torch.tensor([.3, -.7], dtype=p.dtype, requires_grad=True)
        v = weights(point, center, parent, cell, a, custom_mixed=custom,
                    point_tile=tile, candidate_block=block, skin=skin)
        first = torch.autograd.grad((v*seed).sum(), (point, center), create_graph=True)
        second = torch.autograd.grad(sum(x.square().sum() for x in first), (point, center, seed))
        return v, *first, *second
    for x, y in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(x, y, atol=3e-12, rtol=3e-11)


def test_skin_and_blocking_are_numerically_inert():
    p, c, parent, cell, a = fixture()
    reference = weights(p, c, parent, cell, a, skin=0., point_tile=2, candidate_block=16)
    for skin, tile, block in [(0.5, 1, 1), (2., 4, 2)]:
        actual = weights(p, c, parent, cell, a, skin=skin, point_tile=tile, candidate_block=block)
        torch.testing.assert_close(actual, reference, atol=2e-14, rtol=2e-14)


def test_partition_of_unity_and_parent_outside_support():
    p, c, _, cell, a = fixture()
    # No nonzero periodic images within this tiny radius. Request each parent
    # at the identical physical point; their complete domains must agree.
    all_weights = torch.stack([weights(p, c, torch.full((len(p),), i), cell, a)
                               for i in range(len(c))])
    torch.testing.assert_close(all_weights.sum(0), torch.ones(len(p), dtype=p.dtype), atol=2e-14, rtol=0)
    c = torch.cat([c, torch.tensor([[100., 0., 0.]], dtype=p.dtype)])
    a = torch.zeros(len(c), len(c), dtype=p.dtype)
    v = weights(p, c, torch.full((len(p),), 4), cell, a)
    torch.testing.assert_close(v, torch.zeros_like(v), atol=0, rtol=0)


def test_real_radius_membership_rebuild_and_mixed_force_fd():
    p, c, parent, cell, a = fixture()
    p, parent = p[:1], parent[:1]
    # Fourth center crosses the physical radius from the first point.
    c[3] = p[0] + p.new_tensor([3., 0., 0.])
    direction = torch.zeros_like(c); direction[3, 0] = 1.
    def jet(step):
        center = (c + step*direction).requires_grad_()
        v = weights(p, center, parent, cell, a, skin=0., point_tile=1)
        g = torch.autograd.grad(v.sum(), center, create_graph=True)[0]
        h = torch.autograd.grad((g*direction).sum(), center)[0]
        return v.detach().sum(), (g*direction).sum().detach(), h.detach()
    e, first, second = jet(0.)
    for h in (1e-3, 3e-4, 1e-4):
        ep, gp, _ = jet(h); em, gm, _ = jet(-h)
        torch.testing.assert_close((ep-em)/(2*h), first, atol=3e-8, rtol=0)
        # The C3 endpoint has the expected O(h^2) central Hessian error.
        torch.testing.assert_close((gp-gm)/(2*h), (second*direction).sum(), atol=.5*h*h+1e-10, rtol=0)
    # The skin edge changes actual descriptor width, but its value and jets
    # are unaffected because this image already has exactly zero influence.
    c[3] = p[0] + p.new_tensor([3.5, 0., 0.])
    for sign in (-1., 1.):
        moved = c + sign*1e-5*direction
        torch.testing.assert_close(weights(p[:1], moved, parent[:1], cell, a, skin=.5),
                                   weights(p[:1], c, parent[:1], cell, a, skin=.5), atol=0, rtol=0)


def test_old_rank_exchange_does_not_affect_new_force():
    p, c, parent, cell, a = fixture()
    p = p[:1]; parent = parent[:1]
    c[1] = p[0]+p.new_tensor([-2.4, .3, 0.])
    c[2] = p[0]+p.new_tensor([.3, 2.4, 0.])
    direction = torch.zeros_like(c); direction[1, 0] = 1.
    center = c.clone().requires_grad_()
    derivative = torch.autograd.grad(weights(p, center, parent, cell, a).sum(), center)[0]
    h=1e-5
    fd=(weights(p,c+h*direction,parent,cell,a)-weights(p,c-h*direction,parent,cell,a))/(2*h)
    torch.testing.assert_close(fd.sum(),(derivative*direction).sum(),atol=1e-9,rtol=1e-7)


def test_independent_first_and_second_order_finite_differences():
    p,c,parent,cell,a=fixture()
    p=p[:1].requires_grad_();parent=parent[:1];c=c.requires_grad_()
    fun=lambda point,center: weights(point,center,parent,cell,a)
    assert torch.autograd.gradcheck(fun,(p,c),eps=2e-5,atol=2e-7,rtol=2e-5)
    assert torch.autograd.gradgradcheck(fun,(p,c),eps=2e-5,atol=2e-7,rtol=2e-5)


def test_translation_rotation_and_atom_permutation_covariance():
    p,c,parent,cell,a=fixture()
    reference=weights(p,c,parent,cell,a)
    translation=p.new_tensor([2.3,-.7,.9])
    torch.testing.assert_close(weights(p+translation,c+translation,parent,cell,a),reference,atol=2e-14,rtol=2e-14)
    rotation=torch.linalg.qr(p.new_tensor([[.2,.4,-.3],[.5,-.7,.2],[.4,.1,.5]]))[0]
    torch.testing.assert_close(weights(p@rotation,c@rotation,parent,cell@rotation,a),reference,atol=2e-14,rtol=2e-14)
    permutation=torch.tensor([2,0,3,1]);inverse=permutation.argsort()
    torch.testing.assert_close(weights(p,c[permutation],inverse[parent],cell,a[permutation][:,permutation]),reference,atol=2e-14,rtol=2e-14)


def test_skew_periodic_radius_search_is_complete_against_exhaustive_images():
    p, c, parent, _, a = fixture()
    cell = p.new_tensor([[4.,0.,0.],[2.4,3.,0.],[.7,.9,3.5]])
    radius=3.5
    domain = radius_domain(p,c,parent,cell,image_offsets(cell,radius),inner=2.,outer=3.,skin=.5)
    for point in range(len(p)):
        expected={(int(parent[point]),0,0,0)}
        for atom, shift in itertools.product(range(len(c)),itertools.product(range(-4,5),repeat=3)):
            if torch.linalg.vector_norm(p[point]-c[atom]-p.new_tensor(shift)@cell)<radius:
                expected.add((atom,*shift))
        actual={(int(atom),*map(int,shift)) for atom,shift,valid in zip(
            domain.atoms[point],domain.shifts[point],domain.mask[point],strict=True) if valid}
        assert actual==expected


def test_native_batch_permutation_and_mixed_reverse_equal_independent_frames():
    p,c,parent,cell,a=fixture()
    p=torch.stack([p,p+.07]).requires_grad_();c=torch.stack([c,c+.03]).requires_grad_()
    options=dict(partition_policy='smooth-radius-v1',smooth_inner_bohr=2.,smooth_outer_bohr=3.)
    actual,_=periodic_becke_parent_weights_batch(p,c,parent,cell,a,**options)
    expected=torch.stack([periodic_becke_parent_weights(p[i],c[i],parent,cell,a,custom_mixed=True,**options)[0]
                          for i in range(2)])
    torch.testing.assert_close(actual,expected)
    def mixed(v):
        first=torch.autograd.grad(v.square().sum(),(p,c),create_graph=True,retain_graph=True)
        return torch.autograd.grad(sum(x.square().sum() for x in first),(p,c),retain_graph=True)
    for x,y in zip(mixed(actual),mixed(expected),strict=True):torch.testing.assert_close(x,y)
    permuted,_=periodic_becke_parent_weights_batch(p.flip(0),c.flip(0),parent,cell,a,**options)
    torch.testing.assert_close(actual,permuted.flip(0))


def test_invalid_or_uncovered_domains_fail_closed():
    p,c,parent,cell,a=fixture()
    with pytest.raises(ValueError,match='outside every untapered core'):
        weights(p+4.,c,parent,cell,a)
    with pytest.raises(ValueError,match='cached topology'):
        periodic_becke_parent_weights(p,c,parent,cell,a,partition_policy='smooth-radius-v1',
                                      candidate_topology=(torch.zeros(2,1),torch.zeros(2,1,3)))
