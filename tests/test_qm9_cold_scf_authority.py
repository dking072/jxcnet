import numpy as np
import pytest

from scripts.qm9_cold_scf_authority import (
    force_error_statistics, reference_exchange_energy,
    reference_exchange_force, reference_exchange_operator, stationary_known_forces,
    reference_hartree_force, reference_hartree_operator,
)


@pytest.fixture(scope="module")
def molecular_case():
    from pyscf import gto, lib, scf
    lib.num_threads(1)
    mol = gto.M(atom="O 0 0 0; H 0 1.4 1.1; H 1.5 0 1.1", unit="Bohr",
                basis="def2-svpd", verbose=0, max_memory=512)
    mf = scf.RHF(mol)
    mf.direct_scf_tol = 1e-13
    rng = np.random.default_rng(31)
    x, y = rng.normal(size=(2, mol.nao_nr(), 6))
    p, p0 = .03*x@x.T, .02*y@y.T
    return mf, p, p0


def test_reference_scalar_operator_and_force_fd(molecular_case):
    from pyscf import scf
    mf, p, p0 = molecular_case
    v0 = reference_exchange_operator(mf, p0)
    f0 = reference_exchange_force(mf, p, p0)
    rng = np.random.default_rng(8)
    delta = rng.normal(size=p.shape)
    delta = .5*(delta+delta.T)
    eps = 1e-5
    dp_fd = (reference_exchange_energy(p+eps*delta, p0, v0)
             - reference_exchange_energy(p-eps*delta, p0, v0))/(2*eps)
    assert dp_fd == pytest.approx(np.sum(v0*delta), abs=1e-9)
    direction = rng.normal(size=f0.shape)
    direction /= np.linalg.norm(direction)
    xyz = mf.mol.atom_coords()
    for h in (1e-3, 3e-4):
        energies = []
        for sign in (-2, -1, 1, 2):
            mol = mf.mol.copy().set_geom_(xyz+sign*h*direction, unit="Bohr")
            displaced = scf.RHF(mol)
            displaced.direct_scf_tol = 1e-13
            op = reference_exchange_operator(displaced, p0)
            energies.append(reference_exchange_energy(p, p0, op))
        fd = -(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
        assert fd == pytest.approx(np.sum(f0*direction), abs=1e-8)
    np.testing.assert_allclose(f0.sum(axis=0), 0., atol=1e-9)


def test_reference_force_changes_with_density(molecular_case):
    mf, p, p0 = molecular_case
    f1 = reference_exchange_force(mf, p, p0)
    f2 = reference_exchange_force(mf, 1.2*p, p0)
    middle = reference_exchange_force(mf, 1.1*p, p0)
    assert np.linalg.norm(f2-f1) > 1e-3
    np.testing.assert_allclose(middle, .5*(f1+f2), atol=1e-10)


def test_hartree_reference_frozen_density_force_fd(molecular_case):
    from pyscf import scf
    mf, p, p0 = molecular_case
    force = reference_hartree_force(mf, p, p0)
    rng = np.random.default_rng(14)
    direction = rng.normal(size=force.shape)
    direction /= np.linalg.norm(direction)
    for h in (1e-3, 3e-4):
        energies = []
        for sign in (-2, -1, 1, 2):
            mol = mf.mol.copy().set_geom_(mf.mol.atom_coords()+sign*h*direction, unit="Bohr")
            displaced = scf.RHF(mol)
            op = reference_hartree_operator(displaced, p0)
            energies.append(np.sum((p-.5*p0)*op))
        fd = -(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
        assert fd == pytest.approx(np.sum(force*direction), abs=1e-8)
    np.testing.assert_allclose(force.sum(0), 0., atol=1e-8)
    assert np.linalg.norm(force-reference_hartree_force(mf, 1.1*p, p0)) > 1e-3


def test_known_forces_require_retained_occupied_projector(molecular_case):
    from scipy.linalg import eigh
    mf, _, _ = molecular_case
    overlap = mf.mol.intor_symmetric("int1e_ovlp")
    fock = mf.get_hcore()
    _, orbitals = eigh(fock, overlap)
    co = orbitals[:, :mf.mol.nelectron//2]
    p = 2*co@co.T
    terms = stationary_known_forces(mf, p, fock)
    assert set(terms) == {"one_electron", "hartree", "pulay", "nuclear"}
    no_j = stationary_known_forces(mf, p, fock, include_hartree=False)
    assert set(no_j) == {"one_electron", "pulay", "nuclear"}
    for value in terms.values():
        assert value.shape == (mf.mol.natm, 3) and np.isfinite(value).all()
        np.testing.assert_allclose(value.sum(axis=0), 0., atol=1e-8)
    with pytest.raises(ValueError, match="occupied projector"):
        stationary_known_forces(mf, .99*p, fock)


@pytest.mark.parametrize("bad", ["asymmetric", "shape", "nan"])
def test_reference_rejects_bad_density_before_integrals(molecular_case, bad):
    mf, p, p0 = molecular_case
    p = p.copy()
    if bad == "asymmetric":
        p[0, 1] += .1
    elif bad == "shape":
        p = p[:-1]
    else:
        p[0, 0] = np.nan
    with pytest.raises(ValueError, match="density"):
        reference_exchange_force(mf, p, p0)


def test_force_statistic_weights_cartesian_counts():
    result = force_error_statistics([np.ones((1, 3)), np.full((3, 3), 3.)])
    assert result["molecules"] == 2 and result["cartesian_count"] == 12
    assert result["rmse"] == pytest.approx(np.sqrt(7.))
    assert result["mae"] == 2.5 and result["maximum"] == 3.


@pytest.mark.parametrize("bad", [[], [np.empty((0, 3))], [np.ones((2, 4))],
                                  [np.array([[np.nan, 0, 0]])]])
def test_force_statistics_reject_invalid(bad):
    with pytest.raises(ValueError):
        force_error_statistics(bad)
