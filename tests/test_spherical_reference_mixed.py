import math

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA certificate')
@pytest.mark.parametrize('batch,points,waves', [(1, 7, 13), (2, 37, 151)])
@pytest.mark.parametrize('strided', [False, True])
def test_fourier_value_and_complete_mixed_reverse(batch, points, waves, strided):
    from model.learned_hartree.spherical_reference_mixed import spherical_reference_potential_cuda
    torch.manual_seed(70)
    p0 = torch.randn(batch, points, 3, device='cuda', dtype=torch.float64)
    w = torch.randn(waves, 3, device='cuda', dtype=torch.float64)
    k = torch.rand(waves, device='cuda', dtype=torch.float64)
    vol = torch.tensor(25., device='cuda', dtype=torch.float64)
    direction = torch.randn_like(p0)
    def evaluate(compiled):
        r = p0.clone().requires_grad_()
        theta = torch.tensor(.1, device='cuda', dtype=torch.float64, requires_grad=True)
        p = r + theta*r.sin()
        if strided:
            # Production B2 point tiles are strided in the frame dimension.
            # Copying them inside Function.forward loses the mixed edge.
            p = torch.cat((p, p*.3), dim=1)[:, :points]
            if batch > 1:
                assert not p.is_contiguous()
        phase = r @ w.T
        real, imag = phase.cos().sum(1), phase.sin().sum(1)
        if compiled:
            v = spherical_reference_potential_cuda(p, w, real, imag, k, vol)
        else:
            a = p @ w.T
            v = (4*math.pi/vol)*(k*(a.cos()*real[:, None]+a.sin()*imag[:, None])).sum(-1)
        energy = (v*p.sum(-1).sigmoid()).sum()
        force = -torch.autograd.grad(energy, r, create_graph=True)[0]
        gradient = torch.autograd.grad((force-direction).square().sum()+.2*energy, theta)[0]
        return energy.detach(), force.detach(), gradient
    for a, b in zip(evaluate(False), evaluate(True), strict=True):
        torch.testing.assert_close(a, b, atol=2e-8, rtol=2e-11)
