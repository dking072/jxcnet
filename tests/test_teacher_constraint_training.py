import numpy as np
import torch
from pyscf import gto

from model.hybrid.teacher_constraint import (
    constrained_force_error, overlap_force_contraction, restricted_constraint_force,
)


def setup():
    mol = gto.M(atom='H 0 0 0; H .2 .1 1.4', basis='sto-3g', unit='Bohr', verbose=0)
    s = mol.intor('int1e_ovlp')
    co = np.array([[1.], [.6]])
    co /= np.sqrt((co.T @ s @ co).item())
    return mol, torch.tensor(2*co@co.T), torch.tensor(mol.intor('int1e_ipovlp')), torch.tensor([0, 1]), co


def test_cartesian_force_and_parameter_gradient_match_transported_scalar_fd():
    mol, p, ip, owners, co = setup()
    theta = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
    kernel = torch.tensor([[.2, .3], [.3, -.1]], dtype=torch.float64)
    # E(P,t)=theta*(1+t)*P:kernel: explicit and transported paths both live.
    partial = torch.zeros((2, 3), dtype=torch.float64)
    partial[1, 2] = -theta * (p*kernel).sum()
    force = constrained_force_error(partial, theta*kernel, p, ip, owners)
    target = torch.tensor(.12, dtype=torch.float64)
    loss = .5*(force[1, 2]-target)**2
    gradient, = torch.autograd.grad(loss, theta)

    r = mol.atom_coords()
    def energy(t, th):
        displaced = r.copy(); displaced[1, 2] += t
        s = mol.copy().set_geom_(displaced, unit='Bohr').intor('int1e_ovlp')
        ct = co / np.sqrt((co.T@s@co).item())
        return th*(1+t)*np.sum(2*ct@ct.T*kernel.numpy())
    def fd_force(th):
        h = 1e-4
        return -(energy(-2*h, th)-8*energy(-h, th)+8*energy(h, th)-energy(2*h, th))/(12*h)
    np.testing.assert_allclose(force[1, 2].detach(), fd_force(.7), atol=2e-10)
    eps = 1e-4
    gfd = (.5*(fd_force(.7+eps)-target.item())**2 - .5*(fd_force(.7-eps)-target.item())**2)/(2*eps)
    np.testing.assert_allclose(gradient, gfd, atol=2e-8)


def test_frozen_component_errors_add_before_force_contraction():
    _, p, ip, owners, _ = setup()
    v = torch.tensor([[.2, -.1], [-.1, .3]], dtype=torch.float64, requires_grad=True)
    frozen = torch.tensor([[.1, .4], [.4, -.2]], dtype=torch.float64)
    zero = torch.zeros((2, 3), dtype=torch.float64)
    together = constrained_force_error(zero, v+frozen, p, ip, owners)
    apart = constrained_force_error(zero, v, p, ip, owners) + constrained_force_error(zero, frozen, p, ip, owners)
    torch.testing.assert_close(together, apart)
    assert torch.autograd.grad(together.square().sum(), v)[0].norm() > 0
    torch.testing.assert_close(together.sum(0), torch.zeros(3, dtype=torch.float64), atol=1e-14, rtol=0)


def test_closed_shell_matches_two_independent_unit_occupied_spins():
    _, p, ip, owners, _ = setup()
    v = torch.tensor([[.1, .2], [.2, .3]], dtype=torch.float64)
    restricted = restricted_constraint_force(v, p, ip, owners, 2)
    spin_weight = (p/2)@v@(p/2)
    torch.testing.assert_close(restricted, 2*overlap_force_contraction(spin_weight, ip, owners, 2))


def test_linear_overlap_gauge_cancels_partial_force():
    mol, p, ip, owners, _ = setup()
    s = torch.tensor(mol.intor('int1e_ovlp'))
    gauge = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    partial = -overlap_force_contraction(gauge*p, ip, owners, 2)
    error = constrained_force_error(partial, gauge*s, p, ip, owners)
    torch.testing.assert_close(error, torch.zeros_like(error), atol=1e-14, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(error.sum(), gauge)[0], torch.zeros_like(gauge), atol=1e-14, rtol=0)
