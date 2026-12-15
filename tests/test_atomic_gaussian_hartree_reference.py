import os
import numpy as np
import pytest
from pyscf import gto,scf

from scripts.atomic_gaussian_hartree_reference import (
    spherical_source, sources_from_reference, cpu_potential_force, PreparedGaussianReferenceGPU)
from scripts.affine_hartree_reference_authority import atom_source_reference_force


def fixture():
    # Spherical source with an occupied p shell; no atomic SCF needed.
    basis={'H':[[0,[1.1,1.]]],
           'C':[[0,[2.,.6],[.4,.5]],[1,[.8,1.]]]}
    sources={}; blocks={}
    for z in (1,6):
        atom=gto.M(atom=[(z,(0,0,0))],basis=basis,spin=z%2,verbose=0)
        block=np.eye(atom.nao_nr())*(1. if z==1 else 1.5)
        sources[z]=spherical_source(atom,block); blocks[z]=block
    mol=gto.M(atom='C 0 0 0; H 0.7 0.3 1.4; H -1.2 0.2 0.3',
              unit='Bohr',basis=basis,verbose=0)
    p0=np.zeros((mol.nao_nr(),)*2)
    for z,(_,_,lo,hi) in zip(mol.atom_charges(),mol.aoslice_by_atom()):
        p0[lo:hi,lo:hi]=blocks[int(z)]
    rng=np.random.default_rng(3); p=rng.normal(size=p0.shape); p=(p+p.T)/10+p0
    return mol,sources,p,p0


def test_radial_source_and_charge():
    atom=gto.M(atom='C 0 0 0',basis='def2-svpd',verbose=0)
    # Include off-radial s and p coherences, but complete magnetic blocks.
    d=np.zeros((atom.nao_nr(),)*2); loc=atom.ao_loc_nr()
    for i in range(atom.nbas):
        li=atom.bas_angular(i)
        for j in range(atom.nbas):
            if li==atom.bas_angular(j) and li<=1:
                d[loc[i]:loc[i+1],loc[j]:loc[j+1]]=np.eye(2*li+1)/(i+j+1)
    source=spherical_source(atom,d)
    rng=np.random.default_rng(12); xyz=rng.normal(size=(100,3))
    ao=atom.eval_gto('GTOval_sph',xyz)
    np.testing.assert_allclose(source.density(np.linalg.norm(xyz,axis=1)),
                              np.einsum('pi,ij,pj->p',ao,d,ao),atol=1e-12,rtol=1e-12)
    assert source.charge == pytest.approx(np.sum(d*atom.intor('int1e_ovlp')),abs=1e-12)
    for h in (.01,.005,.0025):
        a,q=source.gaussian_charges(h)
        assert q.sum()==pytest.approx(source.charge,abs=1e-11)
        assert np.all(a>0)
    d[loc[4],loc[4]]+=.1
    with pytest.raises(ValueError,match='spherical'):
        spherical_source(atom,d)


def test_one_electron_matches_exact_j_and_force():
    mol,sources,p,p0=fixture()
    exact=scf.hf.get_jk(mol,p0,with_k=False)[0]
    force=atom_source_reference_force(mol,p,p0)
    v,f=cpu_potential_force(mol,p-.5*p0,sources)
    np.testing.assert_allclose(v,exact,atol=2e-8,rtol=0)
    np.testing.assert_allclose(f,force,atol=2e-8,rtol=0)
    np.testing.assert_allclose(f.sum(0),0,atol=1e-12)


def test_same_scalar_force_fd():
    mol,sources,p,p0=fixture(); w=p-.5*p0
    v,force=cpu_potential_force(mol,w,sources)
    xyz=mol.atom_coords(); energies=[]; h=3e-4
    for k in (-2,-1,1,2):
        displaced=xyz.copy(); displaced[1,2]+=k*h
        vm,_=cpu_potential_force(mol.copy().set_geom_(displaced,unit='Bohr'),w,sources)
        energies.append(np.sum(w*vm))
    fd=-(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
    assert force[1,2]==pytest.approx(fd,abs=2e-9)
    delta=np.ones_like(w)/100; eps=1e-4
    assert (np.sum((w+eps*delta)*v)-np.sum((w-eps*delta)*v))/(2*eps)==pytest.approx(
        np.sum(v*delta),abs=1e-10)


def test_translation_rotation_covariance_and_reference_rejection():
    from model.pbe_operator.covariant_grid import ao_rotation_matrix
    mol,sources,p,p0=fixture(); w=p-.5*p0
    rng=np.random.default_rng(9); rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    rotation[:,0]*=np.linalg.det(rotation)
    ao_rotation=ao_rotation_matrix(mol,rotation)
    newmol=mol.copy().set_geom_(mol.atom_coords()@rotation.T+[1.2,-.3,.8],unit='Bohr')
    neww=ao_rotation.T@w@ao_rotation
    v,f=cpu_potential_force(mol,w,sources)
    vr,fr=cpu_potential_force(newmol,neww,sources)
    np.testing.assert_allclose(vr,ao_rotation.T@v@ao_rotation,atol=1e-11,rtol=0)
    np.testing.assert_allclose(fr,f@rotation.T,atol=1e-11,rtol=0)
    assert np.sum(neww*vr)==pytest.approx(np.sum(w*v),abs=1e-11)
    sources_from_reference(mol,p0,basis=mol._basis)
    bad=p0.copy(); bad[0,-1]=bad[-1,0]=.01
    with pytest.raises(ValueError,match='atom-block'):
        sources_from_reference(mol,bad,basis=mol._basis)


@pytest.mark.skipif(os.environ.get('RUN_ATOMIC_J0_GPU_TEST')!='1',reason='explicit bounded GPU audit only')
def test_gpu_one_electron_force_and_no_eri_setup(monkeypatch):
    import cupy as cp
    from pyscf.scf import _vhf
    cp.get_default_memory_pool().set_limit(size=1024**3)
    mol,sources,p,p0=fixture(); w=p-.5*p0
    v,f=cpu_potential_force(mol,w,sources)
    def forbidden(*a,**kw): raise AssertionError('ERI setup called')
    monkeypatch.setattr(_vhf.VHFOpt,'init_cvhf_direct',forbidden)
    monkeypatch.setattr(_vhf,'make_cintopt',forbidden)
    prepared=PreparedGaussianReferenceGPU(mol,sources)
    np.testing.assert_allclose(prepared.operator().get(),v,atol=1e-10,rtol=0)
    np.testing.assert_allclose(prepared.force(w).get(),f,atol=1e-10,rtol=0)
