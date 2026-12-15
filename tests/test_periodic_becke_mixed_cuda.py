import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA certificate')
@pytest.mark.parametrize('count,candidates', [(7, 6), (3, 65)])
def test_full_periodic_becke_mixed_reverse(count, candidates):
    from model.pbe_operator.periodic_becke_mixed_cuda import periodic_becke_mixed_cuda
    torch.manual_seed(89)
    centers = torch.randn(5,3, device='cuda', dtype=torch.float64)
    points = torch.randn(count,3, device='cuda', dtype=torch.float64)
    # Repeated atom labels at distinct image centers test the ownership sum.
    atoms = torch.randint(5, (count,candidates), device='cuda')
    shifts = torch.randn(count,candidates,3, device='cuda', dtype=torch.float64)*3.
    a = torch.randn(5,5, device='cuda', dtype=torch.float64)*.05
    a = a-a.T
    def authority(p,c):
        local = c[atoms]+shifts
        r = torch.linalg.vector_norm(p[:,None]-local, dim=-1)
        d = local[:,:,None]-local[:,None,:]
        diag = torch.eye(candidates,device='cuda',dtype=torch.bool)[None]
        safe = torch.where(diag[...,None], torch.tensor([1.,0.,0.],device='cuda'),d)
        dist = torch.linalg.vector_norm(safe,dim=-1)
        mu = (r[:,:,None]-r[:,None,:])/dist
        smooth = mu+a[atoms[:,:,None],atoms[:,None,:]]*(1.-mu.square())
        for _ in range(3): smooth=.5*smooth*(3.-smooth.square())
        factor=torch.where(diag,torch.ones_like(smooth),.5*(1.-smooth))
        return factor.clamp_min(1e-30).log().sum(-1).softmax(-1)[:,0]
    def evaluate(compiled):
        r = centers.clone().requires_grad_()
        theta = torch.tensor(.15,device='cuda',dtype=torch.float64,requires_grad=True)
        p = points + theta*(r.sum(0)+points.sin())
        value = (periodic_becke_mixed_cuda(p,r,r[atoms]+shifts,atoms,a)
                 if compiled else authority(p,r))
        energy = (value*p.square().sum(-1).sigmoid()).sum()
        force = -torch.autograd.grad(energy,r,create_graph=True)[0]
        bars = torch.autograd.grad((force-.1).square().sum()+energy, (theta,r))
        return value.detach(),force.detach(),*bars
    for actual, expected in zip(evaluate(True),evaluate(False),strict=True):
        torch.testing.assert_close(actual,expected,atol=2e-10,rtol=2e-9)
