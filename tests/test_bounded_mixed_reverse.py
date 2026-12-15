import pytest
import torch

from model.pbe_operator.bounded_mixed_reverse import bounded_mixed_checkpoint


def operation(x, weight, index):
    y = (x @ weight).sin().index_select(0, index)
    return y, y.square().sum(-1)


def test_numerical_second_reverse():
    torch.manual_seed(10)
    x = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    w = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([2, 0, 1])
    def call(x, w):
        return bounded_mixed_checkpoint(operation, x, w, indices)
    assert torch.autograd.gradcheck(call, (x, w))
    assert torch.autograd.gradgradcheck(call, (x, w))


@pytest.mark.parametrize('layers', [1, 3])
def test_complete_mixed_force_gradient(layers):
    torch.manual_seed(8)
    x0 = torch.randn(5, 3, dtype=torch.float64)
    w0 = torch.randn(layers, 3, 3, dtype=torch.float64) * .2
    def evaluate(bounded):
        x = x0.clone().requires_grad_()
        weights = w0.clone().requires_grad_()
        y = x
        for w in weights.unbind():
            fn = lambda a, b: a + (a @ b).sin()
            y = bounded_mixed_checkpoint(fn, y, w) if bounded else fn(y, w)
        # A nonlinear upstream seed and an independent direct parameter path.
        energy = (y.square().sum(-1) * x.sigmoid().sum(-1)).sum()
        force = -torch.autograd.grad(energy, x, create_graph=True)[0]
        loss = (force - .3).square().mean() + .2 * energy
        return force, torch.autograd.grad(loss, weights)[0]
    for a, b in zip(evaluate(False), evaluate(True), strict=True):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)


def test_unused_and_constant_outputs():
    x = torch.randn(2, dtype=torch.float64, requires_grad=True)
    unused = x.detach().clone().requires_grad_()
    fn = lambda a, b: (a.square(), torch.ones_like(b))
    y, _ = bounded_mixed_checkpoint(fn, x, unused)
    first = torch.autograd.grad(y.sum(), (x, unused), create_graph=True)
    second = torch.autograd.grad(first[0].sum(), x)[0]
    torch.testing.assert_close(second, torch.full_like(x, 2.))
    torch.testing.assert_close(first[1], torch.zeros_like(unused))
