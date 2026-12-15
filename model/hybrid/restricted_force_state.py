"""Consistent zero-temperature restricted SCF state for molecular forces.

The force density and its overlap Lagrange multiplier must use the same
occupied subspace, including at a finite SCF stopping tolerance. A damped
or extrapolated density may commute with F without being an occupied
projector; such a state is rebuilt and reconverged before force evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from model.ks.generalized_eigh import solve_fock


PULAY_CONTRACT = 'restricted-retained-density-projected-pulay-v1'
PROJECTOR_TOLERANCE = 1e-9


@torch.no_grad()
def restricted_projector_metrics(density, overlap, nocc):
    """Check electron count and idempotency in the orthonormal AO metric."""
    if (density.ndim != 2 or density.shape != overlap.shape
            or density.shape[0] != density.shape[1] or not 0 < nocc < density.shape[0]):
        raise ValueError('one square restricted density/overlap and a valid nocc are required')
    if density.dtype != torch.float64 or overlap.dtype != torch.float64:
        raise ValueError('force-state consistency checks require FP64 AO matrices')
    chol = torch.linalg.cholesky(overlap)
    d = chol.mT @ density @ chol
    scale = d.norm().clamp_min(1.)
    defect = (.5 * d @ d - d).norm() / scale
    symmetry = (d-d.mT).norm() / scale
    count_error = (d.trace()-2*nocc).abs()
    finite = bool(torch.isfinite(d).all())
    valid = (finite and float(defect) <= PROJECTOR_TOLERANCE
             and float(symmetry) <= PROJECTOR_TOLERANCE and float(count_error) <= 1e-8)
    return dict(valid_restricted_projector=valid,
                relative_projector_defect=float(defect),
                relative_density_asymmetry=float(symmetry),
                electron_count=float(d.trace()),electron_count_error=float(count_error))


def restricted_pulay_density(density, fock, overlap, nocc):
    """W=P F[P] P/2, valid for an idempotent total density P=2 Cocc Cocc^T.

    This is the overlap derivative in the *retained* occupied subspace;
    fresh full-Fock orbitals must not replace that subspace only in W.
    Fractional occupations require a different variational contract.
    """
    metrics = restricted_projector_metrics(density,overlap,nocc)
    if not metrics['valid_restricted_projector']:
        raise ValueError(f'force requires a reconverged restricted occupied projector: {metrics}')
    if fock.shape != density.shape or fock.dtype != torch.float64 or not bool(torch.isfinite(fock).all()):
        raise ValueError('force requires a finite FP64 Fock paired with the retained density')
    weighted = .5 * density @ fock @ density
    return .5*(weighted+weighted.mT)


def restricted_pulay_density_deferred(density, fock, overlap, nocc):
    """(W, check): restricted_pulay_density's W = P F P / 2 queued without host synchronizations, and a ``check()``
    that reads the projector metrics back once and raises the same errors (call it before using W on the host)."""
    if (density.ndim != 2 or density.shape != overlap.shape
            or density.shape[0] != density.shape[1] or not 0 < nocc < density.shape[0]):
        raise ValueError('one square restricted density/overlap and a valid nocc are required')
    if density.dtype != torch.float64 or overlap.dtype != torch.float64:
        raise ValueError('force-state consistency checks require FP64 AO matrices')
    if fock.shape != density.shape or fock.dtype != torch.float64:
        raise ValueError('force requires a finite FP64 Fock paired with the retained density')
    with torch.no_grad():
        chol, info = torch.linalg.cholesky_ex(overlap)
        d = chol.mT @ density @ chol
        scale = d.norm().clamp_min(1.)
        defect = (.5 * d @ d - d).norm() / scale
        symmetry = (d-d.mT).norm() / scale
        count = d.trace()
        count_error = (count-2*nocc).abs()
        flags = torch.stack((info.to(torch.float64), torch.isfinite(d).all().to(torch.float64), defect, symmetry,
                             count, count_error, torch.isfinite(fock).all().to(torch.float64)))
    weighted = .5 * density @ fock @ density
    w = .5*(weighted+weighted.mT)

    def check():
        info_, finite, defect_, symmetry_, count_, count_error_, fock_finite = flags.tolist()
        if info_ != 0:
            torch.linalg.cholesky(overlap)            # (the eager path's error)
        valid = (bool(finite) and defect_ <= PROJECTOR_TOLERANCE and symmetry_ <= PROJECTOR_TOLERANCE
                 and count_error_ <= 1e-8)
        if not valid:
            metrics = dict(valid_restricted_projector=valid, relative_projector_defect=defect_,
                           relative_density_asymmetry=symmetry_, electron_count=count_,
                           electron_count_error=count_error_)
            raise ValueError(f'force requires a reconverged restricted occupied projector: {metrics}')
        if not fock_finite:
            raise ValueError('force requires a finite FP64 Fock paired with the retained density')
    return w, check


@dataclass(frozen=True)
class RestrictedForceState:
    trajectory: object
    density: torch.Tensor
    fock: torch.Tensor
    energies: torch.Tensor
    coefficients: torch.Tensor
    projector_metrics: dict
    projector_rebuilds: int
    total_fock_builds: int


def converge_restricted_force_state(solver, guess, overlap, fock_builder, *, maximum_rebuilds=3):
    """Wrap the unchanged SCF solver with a final occupied-projector check.

    Only a non-idempotent accepted state triggers a rebuild. After rebuilding,
    F is evaluated at the new density and the normal SCF residual is tested
    again. Never change P after its final F[P] or residual certificate.
    """
    if not 0 <= maximum_rebuilds <= 3:
        raise ValueError('occupied-projector repair budget must be between zero and three')
    total_builds = 0
    for rebuild in range(maximum_rebuilds+1):
        trajectory = solver.run_to_threshold(guess,overlap,fock_builder,create_graph=False)
        total_builds += int(trajectory.fock_builds)
        if not bool(trajectory.converged.item()):
            raise ValueError('SCF did not converge for the restricted force state')
        density = trajectory.final_density.detach()
        fock = trajectory.final_step.fock.detach()
        energies,coefficients = solve_fock(fock,overlap)
        metrics = restricted_projector_metrics(density,overlap,solver.config.nocc)
        if metrics['valid_restricted_projector']:
            return RestrictedForceState(trajectory,density,fock,energies.detach(),coefficients.detach(),
                                        metrics,rebuild,total_builds)
        occupied = coefficients[:,:solver.config.nocc]
        guess = (2*occupied@occupied.mT).detach()
    raise ValueError(f'SCF repeatedly stopped at a non-projector density: {metrics}')
