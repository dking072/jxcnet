import pytest
import torch

from scripts.qm9_cs_point_functional import CachedPointHessian, CachedQuadraticPointFunctional


def test_cached_point_hessian_repeated_batched_actions():
    torch.manual_seed(13)
    a = torch.randn(9, 9, dtype=torch.float64)
    h = a + a.T
    shift = torch.randn(9, dtype=torch.float64)
    energy = lambda x: .5*x@h@x + shift@x
    cache = CachedPointHessian(energy, shift, quadratic=True)
    for count in (1, 4, 7):
        x = torch.randn(count, 9, dtype=torch.float64)
        torch.testing.assert_close(cache.action(x), x@h)
        torch.testing.assert_close(cache.action(x[0]), h@x[0])
    with pytest.raises(ValueError, match='quadratic'):
        CachedPointHessian(energy, shift, quadratic=False)


def test_quadratic_point_scalar_and_operator():
    torch.manual_seed(17)
    h = torch.randn(9, 9, dtype=torch.float64)
    h = h+h.T
    b = torch.randn(9, dtype=torch.float64)
    reference = torch.randn(9, dtype=torch.float64)
    energy = lambda x: .5*x@h@x + b@x + 3.
    cache = CachedQuadraticPointFunctional(energy, reference, quadratic=True)
    for _ in range(3):
        rows = torch.randn(9, dtype=torch.float64)
        with torch.no_grad():
            e, v = cache(rows)
        torch.testing.assert_close(e, energy(rows))
        torch.testing.assert_close(v, h@rows+b)


