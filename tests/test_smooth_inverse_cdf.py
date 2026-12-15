import pytest
import torch

from model.pbe_operator.radial_grid_charts import MonotoneRQSCDF
from model.pbe_operator.smooth_inverse_cdf import inverse_bin_jet, inverse_join_half_width


def chart(fraction=.1):
    cdf=MonotoneRQSCDF(4)
    cdf.inverse_join_fraction=fraction
    h=torch.tensor([.2,-.3,.1,.4],dtype=torch.float64)
    d=torch.tensor([.1,.7,-.4,.2,.0],dtype=torch.float64)
    return cdf,h,d


def test_inverse_bin_jet_matches_autograd():
    cdf,h,d=chart(0.)
    heights,derivatives=cdf.parameters(h,d)
    q=torch.tensor([.35],dtype=torch.float64,requires_grad=True)
    i=torch.tensor([1])
    jet=inverse_bin_jet(q,heights[0],heights[1],derivatives[1],derivatives[2],i,4)
    result=cdf.inverse(q,h,d)
    qp=torch.autograd.grad(result.value.sum(),q,create_graph=True)[0]
    qpp=torch.autograd.grad(qp.sum(),q)[0]
    for a,b in zip(jet,(result.value,qp,qpp)):
        torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)


def test_weight_is_derivative_of_the_same_inverse():
    cdf,h,d=chart()
    heights,_=cdf.parameters(h,d)
    knot=heights[0]
    q=(knot+torch.linspace(-.015,.015,63,dtype=h.dtype)).requires_grad_()
    result=cdf.inverse(q,h,d)
    actual=torch.autograd.grad(result.value.sum(),q,create_graph=True)[0]
    torch.testing.assert_close(actual,result.derivative.reciprocal(),rtol=1e-11,atol=1e-11)
    assert bool((actual>0).all())


@pytest.mark.parametrize('boundary',[-1.,0.,1.])
def test_value_and_two_derivatives_close_across_joins(boundary):
    cdf,h,d=chart()
    heights,derivatives=cdf.parameters(h,d)
    half=inverse_join_half_width(heights[0],heights[1],*derivatives[:3],4,.1)
    center=heights[0]+boundary*half
    results=[]
    for offset in [-1e-10,1e-10]:
        q=(center+offset).reshape(1).detach().requires_grad_()
        result=cdf.inverse(q,h,d)
        first=torch.autograd.grad(result.value.sum(),q,create_graph=True)[0]
        second=torch.autograd.grad(first.sum(),q)[0]
        results.append((result.value,first,second))
    for a,b in zip(*results):
        torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-6)


def test_moving_knot_weight_derivative_is_continuous():
    cdf,h,d=chart()
    direction=torch.tensor([.4,-.2,.1,-.3],dtype=h.dtype)
    q=cdf.parameters(h,d)[0][0].detach().reshape(1)
    derivatives=[]
    for offset in [-1e-9,1e-9]:
        s=torch.tensor(offset,dtype=h.dtype,requires_grad=True)
        weight=cdf.inverse(q,h+s*direction,d).derivative.reciprocal()
        derivatives.append(torch.autograd.grad(weight.sum(),s)[0])
    torch.testing.assert_close(*derivatives,rtol=1e-6,atol=1e-6)


def test_height_derivatives_and_double_backward():
    cdf,h,d=chart()
    q=(cdf.parameters(h,d)[0][0]+.001).detach().reshape(1)
    h=h.requires_grad_();d=d.requires_grad_()
    def f(h,d):
        out=cdf.inverse(q,h,d)
        return torch.cat((out.value,out.derivative.reciprocal()))
    assert torch.autograd.gradcheck(f,(h,d),eps=1e-6,atol=1e-5)
    assert torch.autograd.gradgradcheck(f,(h,d),eps=1e-6,atol=1e-4)


def test_legacy_is_exact_away_from_joins():
    smooth,h,d=chart();legacy,_,_=chart(0.)
    heights,_=smooth.parameters(h,d)
    q=torch.cat((h.new_zeros(1),heights.cumsum(-1)-.5*heights,h.new_ones(1)))
    a,b=smooth.inverse(q,h,d),legacy.inverse(q,h,d)
    torch.testing.assert_close(a.value,b.value,rtol=0,atol=0)
    torch.testing.assert_close(a.derivative,b.derivative,rtol=0,atol=0)


@pytest.mark.parametrize('fraction',[.02,.1,.25])
def test_bounded_random_charts_preserve_positive_jacobian(fraction):
    torch.manual_seed(908)
    cdf=MonotoneRQSCDF(8,height_logit_bound=2.,derivative_log_bound=1.3862943611198906)
    cdf.inverse_join_fraction=fraction
    h=3*torch.randn(128,8,dtype=torch.float64)
    d=3*torch.randn(128,9,dtype=torch.float64)
    heights,derivatives=cdf.parameters(h,d)
    center=heights.cumsum(-1)[:,:-1]
    half=inverse_join_half_width(heights[:,:-1],heights[:,1:],
        derivatives[:,:-2],derivatives[:,1:-1],derivatives[:,2:],8,fraction)
    q=(center[:,:,None]+half[:,:,None]*torch.linspace(-1,1,65,dtype=h.dtype)).reshape(128,-1)
    out=cdf.inverse(q,h,d)
    assert bool(torch.isfinite(out.derivative).all())
    assert bool((out.derivative>0).all())
    # A positive Bernstein representation certifies the entire polynomial
    # interval, not only the sampled quantiles above.
    k=torch.arange(1,8)[None,:].expand(128,-1)
    left=inverse_bin_jet(center-half,center-heights[:,:-1],heights[:,:-1],
        derivatives[:,:-2],derivatives[:,1:-1],k-1,8)
    right=inverse_bin_jet(center+half,center,heights[:,1:],
        derivatives[:,1:-1],derivatives[:,2:],k,8)
    q0,d0,dd0=left; q1,d1,dd1=right; span=2*half
    b0,b1,b3,b4=d0,d0+span*dd0/4,d1-span*dd1/4,d1
    b2=5*(q1-q0)/span-b0-b1-b3-b4
    assert bool((torch.stack((b0,b1,b2,b3,b4))>0).all())
