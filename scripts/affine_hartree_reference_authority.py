"""Exact atom-source contraction for an affine Hartree reference (CPU audit).

This is still an ERI authority, NOT an integral-free production backend.
It avoids differentiating two full molecular Coulomb energies and subtracting
them. Only shell quartets with both source AOs on the same atom are visited.
No four-index integral tensor is materialized.
"""
from __future__ import annotations

import time
import numpy as np
from pyscf.scf import jk


def atom_source_reference_force(molecule, density, reference, *, return_metadata=False):
    """Force of (P - P0/2):J[P0], with fixed symmetric AO coefficients.

P0 must be atom-block diagonal and rigidly translated with its atoms. It
must have no additional geometry-dependent coefficients. For each source A,
the derivative on all target AOs is contracted with W=P-P0/2. Translational
invariance of that *single-source integral* gives the source derivative as
minus the sum of its target derivatives. This identity is not post-hoc
removal of net force, and retains the full source-center derivative.

Returns Hartree/bohr, matching the fixed-density force authority.
"""
    p = np.asarray(density, dtype=np.float64)
    p0 = np.asarray(reference, dtype=np.float64)
    n = molecule.nao_nr()
    if p.shape != (n,n) or p0.shape != (n,n):
        raise ValueError('density/reference must match the molecular AO basis')
    if not np.isfinite(p).all() or not np.isfinite(p0).all():
        raise ValueError('nonfinite density')
    if not np.allclose(p,p.T,atol=1e-12,rtol=0) or not np.allclose(p0,p0.T,atol=1e-12,rtol=0):
        raise ValueError('real symmetric density coefficients required')
    slices = molecule.aoslice_by_atom()
    remainder = p0.copy()
    for _,_,start,stop in slices:
        remainder[start:stop,start:stop] = 0
    if np.max(np.abs(remainder), initial=0.) > 1e-12:
        raise ValueError('reference is not atom-block diagonal')
    w = p - .5*p0
    force = np.zeros((molecule.natm,3))
    calls = 0
    started = time.perf_counter()
    for atom,(shell_start,shell_stop,start,stop) in enumerate(slices):
        source = np.ascontiguousarray(p0[start:stop,start:stop])
        if not np.any(source):
            continue
        # PySCF jk returns the spatial (+nabla target AO) integral here,
        # unlike grad.rhf.get_j, whose returned matrix has the minus sign.
        derivative = jk.get_jk(molecule, source, 'ijkl,lk->ij',
            intor='int2e_ip1', aosym='s2kl', comp=3, hermi=0,
            shls_slice=(0,molecule.nbas,0,molecule.nbas,
                        int(shell_start),int(shell_stop),int(shell_start),int(shell_stop)))
        target = np.stack([2*np.einsum('xij,ij->x',derivative[:,lo:hi],w[lo:hi],optimize=True)
                           for _,_,lo,hi in slices])
        force += target
        force[atom] -= target.sum(axis=0)
        calls += 1
    if not return_metadata:
        return force
    return force, dict(schema='atom-source-affine-j-force-authority-v1',
        wall_seconds=time.perf_counter()-started, atom_source_integral_calls=calls,
        largest_derivative_tensor_shape=[3,n,n],
        four_center_eri_calls=calls, three_center_ri_calls=0,
        density_derivative_convention='fixed AO coefficients; rigid atom-block P0',
        integral_free=False, production_qualified=False)
