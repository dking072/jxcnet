"""Force-pass helpers of the molecular runtime (scripts/qm9_cs_excited_force.py): the preconditioned conjugate-
gradient solver of the CPHF / Z-vector equations, and the known stationary force terms (one-electron, overlap
constraint, nuclear) from PySCF one-electron derivative integrals.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch


def pcg(action,rhs,diagonal,*,tolerance=1e-6,maximum=60,initial=None):
    """Preconditioned CG for action(x) = rhs.  ``initial``: a start vector (e.g. the previous MD step's solution
    on the new orbitals): the same stopping test on the same normalized residual, one extra action."""
    scale=torch.linalg.vector_norm(rhs)
    if float(scale)==0: return torch.zeros_like(rhs),dict(iterations=0,true_relative_residual=0.,history=[0.])
    # The response map is linear. Normalize the RHS so near-converged Newton
    # residuals do not probe the FP32 response at an unnecessarily tiny scale.
    normalized=rhs/scale
    if initial is None:
        x=torch.zeros_like(rhs); r=normalized.clone()
    else:
        x=(initial.to(rhs)/scale).clone(); r=normalized-action(x)
    z=r/diagonal; direction=z.clone()
    rz=(r*z).sum()
    history=[]
    # MLES_PCG_ONE_SYNC (default 1): the curvature test and the residual norm read back in one host synchronization
    # per iteration (the same arithmetic; the update is formed before the test and dropped when it fails); 0: the
    # curvature is tested before the update (three synchronizations per iteration)
    one_sync=os.environ.get('MLES_PCG_ONE_SYNC','1')!='0' and rhs.is_cuda
    for iteration in range(maximum):
        value=action(direction); curvature=(direction*value).sum()
        if one_sync:
            alpha=rz/curvature; x_next=x+alpha*direction; r_next=r-alpha*value
            c,residual=torch.stack((curvature.to(torch.float64),
                                    torch.linalg.vector_norm(r_next).to(torch.float64))).tolist()
            if not math.isfinite(c) or c<=0:
                raise ValueError('CPHF operator is not numerically positive definite')
            x,r=x_next,r_next; del x_next,r_next
        else:
            if not torch.isfinite(curvature) or float(curvature)<=0:
                raise ValueError('CPHF operator is not numerically positive definite')
            alpha=rz/curvature; x=x+alpha*direction; r=r-alpha*value
            residual=float(torch.linalg.vector_norm(r))
        history.append(residual)
        if residual<tolerance: break
        z=r/diagonal; new_rz=(r*z).sum(); direction=z+(new_rz/rz)*direction; rz=new_rz
    true=float(torch.linalg.vector_norm(action(x)-normalized))
    if true>max(5*tolerance,1e-5): raise ValueError(f'CPHF residual failed: {true}')
    return (scale*x).detach(),dict(iterations=iteration+1,true_relative_residual=true,
                                  rhs_norm=float(scale),normalized_rhs=True,history=history)



def known_stationary_force_terms(authority, density, energy_weighted_density):
    """One-electron, overlap-constraint and nuclear terms, all Ha/bohr."""
    mol=authority.mol
    grad=authority.nuc_grad_method()
    hprime=grad.hcore_generator(mol)
    f_h=-np.stack([np.einsum('xij,ij->x',hprime(atom),density)
                   for atom in range(mol.natm)])
    ip=mol.intor('int1e_ipovlp')
    f_pulay=np.stack([-2*np.einsum('xij,ij->x',ip[:,start:stop],energy_weighted_density[start:stop])
                     for _,_,start,stop in mol.aoslice_by_atom()])
    return f_h,f_pulay,-grad.grad_nuc(mol),ip
