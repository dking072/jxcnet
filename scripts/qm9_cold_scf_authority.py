"""CPU-only exact reference terms for native QM9 cold-SCF qualification.

These are qualification authorities, NOT integral-free inference or training
components. P and P0 are restricted total AO densities. The accepted rigid
spherical P0 has geometry-independent AO coefficients. Its operator is fixed
within an SCF, but its force must be reevaluated at the final density.
No function in this module runs SCF or accepts stored teacher forces.
"""
from __future__ import annotations

import numpy as np


def _ranges():
    """(omega, coefficient) pairs of the exact-exchange kernel K_w = sum c K(omega) (omega < 0: erfc, > 0: erf,
    0: full range) for the selected functional (model.functional_spec, MLES_FUNCTIONAL at import)."""
    from model.functional_spec import current
    spec = current()
    if spec.name == "wb97xd":
        return ((-0.2, 0.222036), (0.2, 1.0))
    if not spec.exchange_long_range:
        return ((0.0, spec.exchange_full),)
    return ((-spec.omega, spec.exchange_full), (spec.omega, spec.exchange_full + spec.exchange_long_range))


RANGES = _ranges()


def _matrix(value, nao, name):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != (nao, nao) or not np.isfinite(value).all()
            or not np.allclose(value, value.T, rtol=0., atol=1e-9)):
        raise ValueError(f"{name} must be a finite symmetric AO matrix")
    return value


def _contract_atom_rows(mol, derivative, density):
    return np.asarray([
        np.einsum("xij,ij->x", derivative[:, start:stop], density[start:stop])
        for _, _, start, stop in mol.aoslice_by_atom()
    ])


def reference_exchange_operator(authority, reference):
    """V0 = -1/2 [a_SR K_SR(P0) + K_LR(P0)], once per geometry."""
    mol = authority.mol
    p0 = _matrix(reference, mol.nao_nr(), "reference")
    result = np.zeros_like(p0)
    for omega, coefficient in RANGES:
        # Explicit omega is required for PySCF's range-keyed VHF cache.
        result -= .5 * coefficient * authority.get_k(mol, p0, omega=omega)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite exact reference operator")
    return result


def reference_exchange_energy(density, reference, operator):
    """The same scalar contract at teacher, initial, or converged density."""
    nao = np.asarray(reference).shape[0]
    p = _matrix(density, nao, "density")
    p0 = _matrix(reference, nao, "reference")
    v0 = _matrix(operator, nao, "operator")
    return float(np.einsum("ij,ij->", p - .5*p0, v0))


def reference_exchange_force(authority, density, reference):
    """-d[(P-P0/2):V0]/dR at fixed P/P0 AO coefficients, Ha/bohr.

    Polarize E_x(P)=-P:K(P)/4, as in the offline QM9 K0 generator.
    Both cross terms matter. Reusing the cached teacher-P force here would
    miss their dependence on the final SCF density.
    """
    mol = authority.mol
    p = _matrix(density, mol.nao_nr(), "density")
    p0 = _matrix(reference, mol.nao_nr(), "reference")
    grad = authority.nuc_grad_method()
    force = np.zeros((mol.natm, 3))
    for omega, coefficient in RANGES:
        dp = np.asarray(grad.get_k(mol, p, omega=omega))
        d0 = np.asarray(grad.get_k(mol, p0, omega=omega))
        force += coefficient * (
            _contract_atom_rows(mol, dp, p0)
            + _contract_atom_rows(mol, d0, p)
            - _contract_atom_rows(mol, d0, p0))
    if not np.isfinite(force).all():
        raise FloatingPointError("nonfinite exact reference force")
    return force


def reference_hartree_operator(authority, reference):
    """Exact affine J0 operator, constant within an SCF at fixed geometry."""
    p0 = _matrix(reference, authority.mol.nao_nr(), "reference")
    return np.asarray(authority.get_j(authority.mol, p0, hermi=1))


def reference_hartree_force(authority, density, reference):
    """Force of (P-P0/2):J(P0), retaining both source/target derivatives."""
    mol = authority.mol
    p = _matrix(density, mol.nao_nr(), "density")
    p0 = _matrix(reference, mol.nao_nr(), "reference")
    grad = authority.nuc_grad_method()
    dp, d0 = np.asarray(grad.get_j(mol, p)), np.asarray(grad.get_j(mol, p0))
    return -2*(
        _contract_atom_rows(mol, dp, p0) + _contract_atom_rows(mol, d0, p)
        - _contract_atom_rows(mol, d0, p0))


def stationary_known_forces(authority, density, fock, *, include_hartree=True, smooth=None):
    """Exact J, h, nuclei and consistent retained-density Pulay terms.

    Learned B97/K/correction and the affine K0 force are deliberately NOT
    included. Fock must be the actual final F[P], not the teacher Fock or a
    stale extrapolated Fock. The existing production projector/overlap
    contract rejects a fractional/damped density before computing Pulay.
    ``smooth`` (scripts/smooth_metric.SmoothMetric of an SCF in the smooth near-null metric): the projector contract
    and the energy-weighted density use S~ = f(S), and the Pulay density becomes W_eff = Df(S)[W] - Dlambda(S)[P]
    (-Tr(W dS~) + Tr(P dL) = -Tr(W_eff dS)), as the linear-scaling path of qm9_cs_runtime.forces.
    """
    import torch
    from model.hybrid.restricted_force_state import restricted_pulay_density

    mol = authority.mol
    if mol.spin != 0 or mol.nelectron % 2:
        raise ValueError("this qualification authority is closed-shell only")
    p = _matrix(density, mol.nao_nr(), "density")
    f = _matrix(fock, mol.nao_nr(), "Fock")
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"))
    if smooth is None:
        weighted = restricted_pulay_density(
            torch.from_numpy(p), torch.from_numpy(f), torch.from_numpy(overlap),
            mol.nelectron//2).numpy()
    else:
        metric = smooth.metric.double()
        pt = torch.from_numpy(p).to(metric)
        weighted = restricted_pulay_density(pt, torch.from_numpy(f).to(metric), metric, mol.nelectron//2)
        weighted = smooth.pulay(weighted, pt).double().cpu().numpy()
    grad = authority.nuc_grad_method()
    hprime = grad.hcore_generator(mol)
    forces = dict(
        one_electron=-np.stack([
            np.einsum("xij,ij->x", hprime(atom), p) for atom in range(mol.natm)]),
        pulay=-2*_contract_atom_rows(mol, mol.intor("int1e_ipovlp"), weighted),
        nuclear=-grad.grad_nuc(mol),
    )
    if include_hartree:
        forces["hartree"] = -2*_contract_atom_rows(mol, np.asarray(grad.get_j(mol, p)), p)
    if not all(np.isfinite(value).all() for value in forces.values()):
        raise FloatingPointError("nonfinite known stationary force terms")
    return forces


def force_error_statistics(errors):
    """Cartesian-count-weighted accuracy across variable-size molecules."""
    errors = [np.asarray(value, dtype=np.float64) for value in errors]
    if not errors or any(value.ndim != 2 or value.shape[1] != 3
                         or not value.size or not np.isfinite(value).all()
                         for value in errors):
        raise ValueError("nonempty finite atom-by-Cartesian force errors required")
    count = sum(value.size for value in errors)
    return dict(molecules=len(errors), cartesian_count=count,
        rmse=float(np.sqrt(sum(np.square(value).sum() for value in errors)/count)),
        mae=float(sum(np.abs(value).sum() for value in errors)/count),
        maximum=float(max(np.abs(value).max() for value in errors)))
