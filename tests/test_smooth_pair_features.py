import pytest
import torch
from model.pbe_operator.smooth_pair_features import compact_c2_absolute, symmetric_pair_features


@pytest.mark.parametrize('width',[0.01,0.1,1.])
def test_compact_absolute_is_even_c2_and_exact_outside(width):
    x=torch.tensor([-2.,-1.,-.999999,-1e-8,0.,1e-8,.999999,1.,2.],dtype=torch.float64)*width
    x.requires_grad_()
    y=compact_c2_absolute(x,width)
    g=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
    h=torch.autograd.grad(g.sum(),x)[0]
    torch.testing.assert_close(y,y.flip(0))
    torch.testing.assert_close(g,-g.flip(0))
    torch.testing.assert_close(h,h.flip(0))
    outside=x.detach().abs()>=width
    torch.testing.assert_close(y[outside],x[outside].abs(),rtol=0,atol=0)
    torch.testing.assert_close(g[outside],x[outside].sign(),rtol=0,atol=0)
    torch.testing.assert_close(h[outside],torch.zeros_like(h[outside]),rtol=0,atol=0)
    assert g.abs().max()<=1
    assert h.min()>=-1e-12
    assert abs(float(g[3]-g[5]))<4e-8
    assert abs(float(h[2]-h[1]))<4e-6/width


def test_legacy_exact_and_pair_exchange_symmetric():
    torch.manual_seed(128)
    x=torch.randn(2,3,3,7,dtype=torch.float64,requires_grad=True)
    legacy=torch.cat((.5*(x+x.transpose(1,2)),(x-x.transpose(1,2)).abs()),-1)
    torch.testing.assert_close(symmetric_pair_features(x),legacy,rtol=0,atol=0)
    for width in (0.,.1):
        y=symmetric_pair_features(x,width)
        torch.testing.assert_close(y,y.transpose(1,2),rtol=0,atol=0)


def test_smooth_absolute_first_and_second_derivatives():
    x=torch.tensor([-.35,-.15,0.,.12,.4],dtype=torch.float64,requires_grad=True)
    fun=lambda t:compact_c2_absolute(t,.2)
    assert torch.autograd.gradcheck(fun,(x,))
    assert torch.autograd.gradgradcheck(fun,(x,))


@pytest.mark.parametrize('width',[-1.,float('inf'),float('nan')])
def test_invalid_width_rejected(width):
    with pytest.raises(ValueError):compact_c2_absolute(torch.zeros(2),width)
