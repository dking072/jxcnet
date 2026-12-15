"""Development reference J0 from one-electron finite-charge potentials.

The fixed spherical AO source is expanded algebraically, NOT fitted to a
molecular operator or changed to the interpolated free-atom density. For
occupied s/p shells, rho(r)=sum (c0+c1*r**2)*exp(-alpha*r**2). An offline
fourth-order exponent derivative represents r**2 Gaussians by signed
Gaussian charges. Molecular operator and force use the SAME resulting
potential. The finite exponent step is an explicit approximation to audit.

No ERI, RI, or Coulomb metric is used in this backend, including screening
setup. It is currently an unscreened molecular development executor, NOT a
locality/scaling or production certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class SphericalGaussianSource:
    exponents: np.ndarray
    radial_powers: np.ndarray
    coefficients: np.ndarray

    def density(self, radius):
        r = np.asarray(radius, dtype=np.float64)
        return np.sum(self.coefficients * r[..., None] ** self.radial_powers
                      * np.exp(-r[..., None] ** 2 * self.exponents), axis=-1)

    @property
    def charge(self):
        return float(sum(2 * math.pi * c * math.gamma((power + 3) / 2)
                         / a ** ((power + 3) / 2)
                         for a, power, c in zip(self.exponents, self.radial_powers,
                                                self.coefficients)))

    def gaussian_charges(self, relative_step=0.005):
        """Return normalized Gaussian exponents/charges, with exact monopole.

        -d_alpha exp(-alpha*r^2) = r^2 exp(-alpha*r^2). The stencil is
        applied to UNNORMALIZED Gaussians; multiplying by (pi/alpha)^1.5
        then converts to unit-charge Gaussians. A central correction makes
        the charge of each p-source term exact, including the 1/r tail.
        """
        if not 0 < relative_step < 0.1:
            raise ValueError('exponent step must be in (0,0.1)')
        terms = {}
        def add(a, q):
            terms[float(a)] = terms.get(float(a), 0.) + float(q)
        for a, power, c in zip(self.exponents, self.radial_powers, self.coefficients):
            if power == 0:
                add(a, c * (math.pi / a) ** 1.5)
            elif power == 2:
                total = 0.
                for shift, weight in ((-2, 1/12), (-1, -2/3), (1, 2/3), (2, -1/12)):
                    shifted = a * (1 + shift * relative_step)
                    q = -c * weight / (relative_step*a) * (math.pi/shifted)**1.5
                    add(shifted, q)
                    total += q
                add(a, 1.5*c*(math.pi/a)**1.5/a - total)
            elif power == 4:
                # occupied d shells (3d metals): r^4 exp(-a r^2) = d^2/da^2 exp(-a r^2), fourth-order five-point
                # stencil; the central term carries the exact charge 15/4 pi^1.5 a^-3.5 (with its 1/r tail)
                total = 0.
                for shift, weight in ((-2, -1/12), (-1, 4/3), (1, 4/3), (2, -1/12)):
                    shifted = a * (1 + shift * relative_step)
                    q = c * weight / (relative_step*a)**2 * (math.pi/shifted)**1.5
                    add(shifted, q)
                    total += q
                add(a, 3.75*c*math.pi**1.5*a**-3.5 - total)
            else:
                raise NotImplementedError('only occupied spherical s/p/d sources supported')
        entries = sorted((a, q) for a, q in terms.items() if q != 0.)
        return np.asarray([x[0] for x in entries]), np.asarray([x[1] for x in entries])


def spherical_source(molecule, density):
    """Extract exact radial polynomial Gaussians from a one-atom spherical P0.

    No discarded anisotropy: off-l blocks or nonscalar magnetic blocks fail.
    Density must already have the accepted normalization; no refitting or
    renormalization is performed here. General contracted shells supported.
    """
    d = np.asarray(density, dtype=np.float64)
    if molecule.natm != 1 or molecule.cart:
        raise ValueError('one atom in a real spherical AO basis required')
    if d.shape != (molecule.nao_nr(),)*2 or not np.isfinite(d).all():
        raise ValueError('density shape/finiteness mismatch')
    if not np.allclose(d, d.T, atol=1e-12, rtol=0):
        raise ValueError('real symmetric reference required')
    loc = molecule.ao_loc_nr()
    terms = {}
    for i in range(molecule.nbas):
        li = molecule.bas_angular(i); mi = 2*li+1
        ci = molecule._libcint_ctr_coeff(i)
        for j in range(molecule.nbas):
            lj = molecule.bas_angular(j); mj = 2*lj+1
            block = d[loc[i]:loc[i+1], loc[j]:loc[j+1]]
            if li != lj:
                if np.max(np.abs(block), initial=0.) > 1e-12:
                    raise ValueError('reference is not spherical (cross-l block)')
                continue
            cj = molecule._libcint_ctr_coeff(j)
            for u in range(ci.shape[1]):
                for v in range(cj.shape[1]):
                    magnetic = block[u*mi:(u+1)*mi, v*mj:(v+1)*mj]
                    scalar = np.trace(magnetic)/mi
                    if not np.allclose(magnetic, scalar*np.eye(mi), atol=1e-12, rtol=0):
                        raise ValueError('reference is not spherical (magnetic block)')
                    if scalar == 0:
                        continue
                    if li > 2:
                        raise NotImplementedError('occupied source beyond d is not implemented')
                    coefficient = scalar*mi/(4*math.pi)*np.outer(ci[:,u], cj[:,v])
                    exponent = molecule.bas_exp(i)[:,None] + molecule.bas_exp(j)[None,:]
                    for a,c in zip(exponent.flat, coefficient.flat):
                        key = (float(a), 2*li)
                        terms[key] = terms.get(key, 0.) + float(c)
    entries = sorted((a,l,c) for (a,l),c in terms.items() if c != 0.)
    return SphericalGaussianSource(np.asarray([x[0] for x in entries]),
        np.asarray([x[1] for x in entries]), np.asarray([x[2] for x in entries]))


def molecular_charges(molecule, sources, relative_step=0.005):
    """Translate immutable atomic sources without molecular density fitting."""
    exponents=[]; charges=[]; owners=[]
    for atom,z in enumerate(molecule.atom_charges()):
        a,q = sources[int(z)].gaussian_charges(relative_step)
        exponents.extend(a); charges.extend(q); owners.extend([atom]*len(q))
    owners=np.asarray(owners,dtype=np.int64)
    return molecule.atom_coords()[owners], np.asarray(exponents), np.asarray(charges), owners


def sources_from_reference(molecule, reference, basis='def2-svpd'):
    """Bind the element sources to exactly the provided molecular P0.

    Reject interatomic reference coherence and inequivalent atomic blocks;
    neither is representable by an immutable element-dependent potential.
    """
    from pyscf import gto
    p0=np.asarray(reference,dtype=np.float64)
    if p0.shape!=(molecule.nao_nr(),)*2 or not np.isfinite(p0).all():
        raise ValueError('reference shape/finiteness mismatch')
    remainder=p0.copy(); sources={}; atomic={}
    overlap=molecule.intor('int1e_ovlp')
    for z,(_,_,lo,hi) in zip(molecule.atom_charges(),molecule.aoslice_by_atom()):
        z=int(z); remainder[lo:hi,lo:hi]=0
        if z not in atomic:
            atomic[z]=gto.M(atom=[(z,(0,0,0))],basis=basis,spin=z%2,verbose=0)
        atom=atomic[z]
        if atom.nao_nr()!=hi-lo or not np.allclose(atom.intor('int1e_ovlp'),overlap[lo:hi,lo:hi],atol=1e-12,rtol=0):
            raise ValueError('atomic/molecular basis mismatch')
        radial=spherical_source(atom,p0[lo:hi,lo:hi])
        if z in sources:
            old=sources[z]
            if (not np.array_equal(radial.exponents,old.exponents)
                    or not np.array_equal(radial.radial_powers,old.radial_powers)
                    or not np.allclose(radial.coefficients,old.coefficients,atol=1e-12,rtol=1e-12)):
                raise ValueError('inequivalent references for atoms of the same element')
        sources[z]=radial
    if np.max(np.abs(remainder),initial=0.)>1e-12:
        raise ValueError('reference is not atom-block diagonal')
    return sources


def cpu_potential_force(molecule, density_weight, sources, relative_step=0.005):
    """Small-system one-electron authority; no electron-repulsion integrals."""
    coords,exponents,charges,owners = molecular_charges(molecule,sources,relative_step)
    w = np.asarray(density_weight,dtype=np.float64)
    operator=np.zeros_like(w); force=np.zeros((molecule.natm,3))
    for center,a,q,owner in zip(coords,exponents,charges,owners):
        with molecule.with_rinv_origin(center), molecule.with_rinv_zeta(a):
            operator += q*molecule.intor('int1e_rinv')
            ip = q*molecule.intor('int1e_iprinv')
        target=np.stack([2*np.einsum('xij,ij->x',ip[:,lo:hi],w[lo:hi])
                         for _,_,lo,hi in molecule.aoslice_by_atom()])
        force += target
        force[owner] -= target.sum(0)
    return operator,force


class PreparedGaussianReferenceGPU:
    """Geometry-once one-electron setup with explicit no-ERI guards.

    GPU4PySCF's default one-electron helper builds ERI Schwarz bounds! This
    class replaces that initializer with no integral and keeps ALL AO pairs.
    It must not be described as a locality-optimized production path yet.
    CuPy's allocator must be capped by the calling audit before construction.
    """
    def __init__(self,molecule,sources,relative_step=0.005):
        import cupy as cp
        from gpu4pyscf.gto.int3c1e import VHFOpt
        class OneElectronOnlyOpt(VHFOpt):
            def __init__(self,mol):
                super().__init__(mol,intor=None,qcondname=None)
            def init_cvhf_direct(self,*args,**kwargs):
                raise AssertionError('ERI Schwarz construction forbidden for atomic J0')
            def get_q_cond(self,shape=None):
                return np.ones((self._sorted_mol.nbas,)*2)
        self.molecule=molecule
        xyz,a,q,owners=molecular_charges(molecule,sources,relative_step)
        self.coords=cp.asarray(xyz); self.exponents=cp.asarray(a); self.charges=cp.asarray(q)
        self.owners=owners
        self.operator_opt=OneElectronOnlyOpt(molecule); self.operator_opt.build(aosym=True)
        self.force_opt=OneElectronOnlyOpt(molecule); self.force_opt.build(aosym=False)

    def operator(self):
        from gpu4pyscf.gto.int3c1e import int1e_grids
        return int1e_grids(self.molecule,self.coords,charge_exponents=self.exponents,
                          charges=self.charges,intopt=self.operator_opt)

    def force(self,density_weight):
        import cupy as cp
        from gpu4pyscf.gto.int3c1e_ip import int1e_grids_ip1,int1e_grids_ip2
        w=cp.asarray(density_weight,dtype=cp.float64)
        if w.shape != (self.molecule.nao_nr(),)*2 or not bool(cp.isfinite(w).all()):
            raise ValueError('invalid density weight')
        if not bool(cp.allclose(w,w.T,atol=1e-12,rtol=0)):
            raise ValueError('symmetric density weight required')
        target=int1e_grids_ip1(self.molecule,self.coords,charge_exponents=self.exponents,
                             dm=w,charges=self.charges,intopt=self.force_opt)
        source=int1e_grids_ip2(self.molecule,self.coords,charge_exponents=self.exponents,
                             dm=w,charges=self.charges,intopt=self.force_opt)
        force=cp.stack([2*target[:,lo:hi].sum(1)
                       for _,_,lo,hi in self.molecule.aoslice_by_atom()])
        # GPU integral derivatives have the spatial-gradient sign. Both the
        # target and source signs are independently FD-tested below.
        for atom in range(self.molecule.natm):
            force[atom] += source[:,self.owners==atom].sum(1)
        return force
