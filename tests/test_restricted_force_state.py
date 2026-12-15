import pytest
import torch

from model.hybrid.restricted_force_state import (
    converge_restricted_force_state, restricted_projector_metrics, restricted_pulay_density,
)
from model.pbe_operator.scf_solver import SCFSolver, SCFSolverConfig
from model.ks.generalized_eigh import inv_sqrt_spd, solve_fock


def test_pulay_uses_retained_subspace_and_is_its_metric_derivative():
    dtype=torch.float64
    s=torch.tensor([[1.3,.1,0.],[.1,1.1,.04],[0.,.04,.9]],dtype=dtype,requires_grad=True)
    c=torch.tensor([[.7],[.5],[.1]],dtype=dtype)
    c=c@inv_sqrt_spd(c.mT@s.detach()@c)
    p=2*c@c.mT
    f=torch.tensor([[-2.,.3,.1],[.3,-.5,.2],[.1,.2,1.]],dtype=dtype)
    live=c@inv_sqrt_spd(c.mT@s@c)
    scalar=2*torch.trace(live.mT@f@live)
    expected=-torch.autograd.grad(scalar,s)[0]
    w=restricted_pulay_density(p,f,s,1)
    torch.testing.assert_close(w,expected,atol=1e-12,rtol=1e-10)
    eps,new=solve_fock(f,s)
    assert (w-(2*new[:,:1]*eps[:1])@new[:,:1].mT).norm()>.1


def test_pulay_matches_canonical_limit_and_ao_rotation():
    torch.manual_seed(814)
    dtype=torch.float64
    raw=torch.randn(6,6,dtype=dtype); s=raw@raw.mT+torch.eye(6,dtype=dtype)
    raw=torch.randn(6,6,dtype=dtype); f=.5*(raw+raw.mT)
    eps,c=solve_fock(f,s); p=2*c[:,:2]@c[:,:2].mT
    w=restricted_pulay_density(p,f,s,2)
    torch.testing.assert_close(w,(2*c[:,:2]*eps[:2])@c[:,:2].mT)
    q,_=torch.linalg.qr(torch.randn(6,6,dtype=dtype))
    rotated=restricted_pulay_density(q.mT@p@q,q.mT@f@q,q.mT@s@q,2)
    torch.testing.assert_close(rotated,q.mT@w@q,atol=1e-12,rtol=1e-10)


def test_commuting_fractional_guess_is_rebuilt_and_fock_rechecked():
    dtype=torch.float64
    s=torch.eye(3,dtype=dtype)
    guess=torch.diag(torch.tensor([1.9,.1,0.],dtype=dtype))
    calls=[]
    def builder(p,*,create_graph):
        assert not create_graph
        calls.append(p.clone())
        return torch.diag(p.new_tensor([-2.,-.5,1.]))+.01*p
    solver=SCFSolver(SCFSolverConfig(nocc=1,residual_tolerance_ha=1e-10,maximum_iterations=10))
    result=converge_restricted_force_state(solver,guess,s,builder)
    assert result.projector_rebuilds==1 and result.total_fock_builds==2
    assert len(calls)==2 and not torch.equal(calls[0],calls[1])
    torch.testing.assert_close(result.density,torch.diag(guess.new_tensor([2.,0.,0.])))
    torch.testing.assert_close(result.fock,torch.diag(guess.new_tensor([-1.98,-.5,1.])))
    assert result.projector_metrics['valid_restricted_projector']
    with pytest.raises(ValueError,match='occupied projector'):
        restricted_pulay_density(guess,result.fock,s,1)


def test_idempotent_guess_is_not_unnecessarily_changed():
    s=torch.eye(3,dtype=torch.float64); p=torch.diag(s.new_tensor([2.,0.,0.]))
    f=torch.diag(s.new_tensor([-1.,.2,1.]))
    solver=SCFSolver(SCFSolverConfig(nocc=1))
    result=converge_restricted_force_state(solver,p,s,lambda *a,**kw:f)
    assert result.projector_rebuilds==0 and result.total_fock_builds==1
    torch.testing.assert_close(result.density,p,atol=0,rtol=0)
    bad=2*p
    assert not restricted_projector_metrics(bad,s,1)['valid_restricted_projector']
