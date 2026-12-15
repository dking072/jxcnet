"""ROKSMixin._rotate: c exp(K) of an optimizer rotation (occupied rows, zero virtual-virtual block) from the economy
2 no x 2 no exponential equals c @ matrix_exp(K) (FP64) and keeps c orthonormal."""
import torch

from scripts.pbeh40_fast_roks import ROKSMixin, _antisym_full


def test_economy_rotation_matches_dense_exponential():
    g = torch.Generator().manual_seed(4)
    n, no = 90, 17
    c, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    d = 0.05 * torch.randn(no, n, generator=g, dtype=torch.float64)
    d[:, :no] = 0.5 * (d[:, :no] - d[:, :no].mT)
    dense = c @ torch.linalg.matrix_exp(_antisym_full(d, n))
    mine = ROKSMixin._rotate(c, d)
    assert float((mine - dense).abs().max()) < 1e-13
    assert float((mine.mT @ mine - torch.eye(n, dtype=torch.float64)).abs().max()) < 1e-13
