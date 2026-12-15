import pytest
import torch

from model.pbe_operator.radial_grid_charts import MonotoneRQSCDF
from model.pbe_operator.smooth_inverse_cdf import (
    inverse_bin_jet, inverse_join_half_width, hermite_derivative_bernstein,
    smooth_hermite_jet, quintic_hermite_jet,
)


@pytest.mark.parametrize('order', [3, 4])
def test_analytic_high_jets_match_autograd(order):
    cdf = MonotoneRQSCDF(8)
    torch.manual_seed(198)
    heights, derivatives = cdf.parameters(
        torch.randn(8, dtype=torch.float64), torch.randn(9, dtype=torch.float64))
    index = torch.arange(8)
    mass = heights.cumsum(-1) - heights
    q = (mass + .37*heights).requires_grad_()
    jet = inverse_bin_jet(q, mass, heights, derivatives[:-1], derivatives[1:], index, 8, order=order)
    current = jet[0]
    for analytic in jet[1:]:
        current = torch.autograd.grad(current.sum(), q, create_graph=True)[0]
        torch.testing.assert_close(analytic, current, rtol=2e-10, atol=1e-7)


@pytest.mark.parametrize('order', [2, 3, 4])
def test_hermite_matches_every_endpoint_derivative(order):
    left = tuple(torch.tensor(v, dtype=torch.float64) for v in (.2, 1.1, -.4, .8, -.2)[:order+1])
    right = tuple(torch.tensor(v, dtype=torch.float64) for v in (.27, 1.2, .3, -.2, .7)[:order+1])
    span = torch.tensor(.06, dtype=torch.float64)
    for t0, expected in ((0., left), (1., right)):
        t = torch.tensor(t0, dtype=torch.float64, requires_grad=True)
        value, derivative = smooth_hermite_jet(t, span, left, right)
        actual = value
        torch.testing.assert_close(actual, expected[0], rtol=1e-11, atol=1e-11)
        for k in range(1, order+1):
            actual = torch.autograd.grad(actual, t, create_graph=True)[0]/span
            torch.testing.assert_close(actual, expected[k], rtol=1e-7, atol=1e-7)
            if k == 1:
                torch.testing.assert_close(actual, derivative, rtol=1e-12, atol=1e-12)


def test_bernstein_quintic_matches_existing_join():
    torch.manual_seed(44)
    left, right = (tuple(torch.rand(17, dtype=torch.float64) for _ in range(3)) for _ in range(2))
    span = torch.full((17,), .2, dtype=torch.float64)
    t = torch.linspace(0, 1, 17, dtype=torch.float64)
    for a, b in zip(smooth_hermite_jet(t, span, left, right), quintic_hermite_jet(t, span, left, right)):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('order', [3, 4])
@pytest.mark.parametrize('fraction', [.02, .1, .25])
def test_bounded_high_order_join_has_positive_jacobian(order, fraction):
    torch.manual_seed(908)
    cdf = MonotoneRQSCDF(8, height_logit_bound=2., derivative_log_bound=1.3862943611198906)
    h, d = cdf.parameters(3*torch.randn(128,8,dtype=torch.float64),
                         3*torch.randn(128,9,dtype=torch.float64))
    center = h.cumsum(-1)[:, :-1]
    half = inverse_join_half_width(h[:,:-1], h[:,1:], d[:,:-2], d[:,1:-1], d[:,2:], 8, fraction)
    k = torch.arange(1,8)[None,:].expand(128,-1)
    left = inverse_bin_jet(center-half,center-h[:,:-1],h[:,:-1],d[:,:-2],d[:,1:-1],k-1,8,order=order)
    right = inverse_bin_jet(center+half,center,h[:,1:],d[:,1:-1],d[:,2:],k,8,order=order)
    coefficients = torch.stack(hermite_derivative_bernstein(2*half,left,right))
    assert torch.isfinite(coefficients).all()
    assert (coefficients > 0).all()


@pytest.mark.parametrize('order', [3, 4])
@pytest.mark.parametrize('side', [-1., 1.])
def test_moving_join_weight_hessian_is_continuous(order, side):
    cdf = MonotoneRQSCDF(4)
    cdf.inverse_join_fraction = .1
    cdf.inverse_join_order = order
    h = torch.tensor([.2,-.3,.1,.4], dtype=torch.float64)
    d = torch.tensor([.1,.7,-.4,.2,.0], dtype=torch.float64)
    heights, derivatives = cdf.parameters(h, d)
    half = inverse_join_half_width(heights[0], heights[1], *derivatives[:3], 4, .1)
    q = (heights[0] + side*half).detach().reshape(1)
    direction = torch.tensor([.4,-.2,.1,-.3], dtype=h.dtype)
    records = []
    for offset in (-1e-10, 1e-10):
        s = torch.tensor(offset, dtype=h.dtype, requires_grad=True)
        weight = cdf.inverse(q, h+s*direction, d).derivative.reciprocal()
        values = [weight]
        for _ in range(order-1):
            values.append(torch.autograd.grad(values[-1].sum(), s, create_graph=True)[0])
        records.append(values)
    for left, right in zip(*records):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('order', [3, 4])
def test_high_order_join_weight_is_same_scalar_derivative(order):
    cdf = MonotoneRQSCDF(4)
    cdf.inverse_join_fraction = .1
    cdf.inverse_join_order = order
    h = torch.tensor([.2,-.3,.1,.4], dtype=torch.float64, requires_grad=True)
    d = torch.tensor([.1,.7,-.4,.2,.0], dtype=torch.float64, requires_grad=True)
    q = (cdf.parameters(h, d)[0][0]+torch.linspace(-.005,.005,13,dtype=h.dtype)).detach().requires_grad_()
    out = cdf.inverse(q, h, d)
    derivative = torch.autograd.grad(out.value.sum(),q,create_graph=True)[0]
    torch.testing.assert_close(derivative, out.derivative.reciprocal(), rtol=2e-11, atol=2e-11)
    def scalar(h, d):
        result = cdf.inverse(q.detach(),h,d)
        return torch.cat((result.value, result.derivative.reciprocal()))
    assert torch.autograd.gradcheck(scalar,(h,d),eps=1e-6,atol=2e-5)
    assert torch.autograd.gradgradcheck(scalar,(h,d),eps=1e-6,atol=2e-4)
