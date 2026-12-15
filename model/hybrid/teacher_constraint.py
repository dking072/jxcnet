"""Teacher-density occupied-span force transport (no SCF or inverse).

For restricted total P=2 Co Co.T, W=P V P/2.  At the teacher geometry
the scalar derivative along occupied-span orthonormalization is
F=-partial_R E + W:dS.  This is NOT a BO force away from stationarity.
All quantities are in atomic units.  The operator must remain in the
parameter graph when this contraction participates in a force loss.
"""
from __future__ import annotations

import torch


def overlap_force_contraction(weight, overlap_ip1, ao_atom, atoms):
    """W:dS without materializing (3*Natom, NAO, NAO) derivatives.

    ip1 differentiates the electronic coordinate of the bra AO (PySCF
    int1e_ipovlp convention); a nuclear derivative therefore has minus sign.
    W is symmetrized so this also handles roundoff/non-symmetric inputs.
    """
    if weight.ndim != 2 or weight.shape[0] != weight.shape[1]:
        raise ValueError("weight must be one square AO matrix")
    if overlap_ip1.shape != (3, *weight.shape) or ao_atom.shape != weight.shape[:1]:
        raise ValueError("overlap derivative/owner shape mismatch")
    symmetric = .5 * (weight + weight.mT)
    per_row = -2 * torch.einsum("xij,ij->ix", overlap_ip1.to(weight), symmetric)
    return weight.new_zeros((atoms, 3)).index_add(
        0, ao_atom.to(device=weight.device, dtype=torch.long), per_row)


def restricted_constraint_force(operator, teacher_density, overlap_ip1, ao_atom, atoms):
    """Return the operator-dependent overlap force for fixed teacher total P.

    Cast before contracting: diffuse-basis cancellations need FP64 even
    when the learned operator is computed in FP32.  Casting preserves its
    gradient.  The caller owns the fixed-P force and all reference terms.
    """
    p = teacher_density.to(device=operator.device, dtype=torch.float64)
    v = operator.to(torch.float64)
    if p.shape != v.shape:
        raise ValueError("teacher total density/operator shape mismatch")
    return overlap_force_contraction(.5 * p @ v @ p, overlap_ip1, ao_atom, atoms)


def constrained_force_error(partial_error, operator_error, teacher_density,
                            overlap_ip1, ao_atom):
    """Signed assembled error; linearity includes frozen component errors.

    The exact teacher is stationary, so subtracting the exact teacher
    operator in W gives the complete constrained-force error at teacher P.
    Never pass the neutral reference or spin deformation as teacher_density.
    """
    correction = restricted_constraint_force(operator_error, teacher_density,
        overlap_ip1, ao_atom, partial_error.shape[0])
    return partial_error.to(correction) + correction
