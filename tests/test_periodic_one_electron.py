"""scripts/periodic_one_electron.py against host PySCF on small orthorhombic, triclinic and hexagonal cells with s/p
projectors and two-term h (GTH-PBE Cl, S, Na, H): S, T, V_nl, their fixed-P gradients and the Ewald term."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


LATTICES = {"orthorhombic": np.diag([5.2, 5.6, 5.9]),
            "triclinic": np.array([[5.2, 0.0, 0.0], [1.3, 5.4, 0.0], [-0.9, 1.1, 5.7]]),
            "hexagonal": np.array([[5.6, 0.0, 0.0], [-2.8, 5.6 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 6.1]])}


def _cell(lattice="orthorhombic"):
    from pyscf.pbc import gto
    cell = gto.Cell()
    cell.atom = "Cl 0.1 0.2 0.3; S 2.1 0.4 1.9; Na 0.9 2.6 1.1; H 3.0 3.1 0.2"
    cell.a = LATTICES[lattice]
    cell.unit = "Angstrom"
    cell.basis = "gth-dzvp"
    cell.pseudo = "gth-pbe"
    cell.spin = 1
    cell.precision = 1e-12
    cell.verbose = 0
    return cell.build()


@pytest.mark.parametrize("lattice", sorted(LATTICES))
def test_matrices_gradients_ewald(lattice):
    from pyscf.pbc.gto import ewald_methods
    from pyscf.pbc.gto.pseudo import pp_int
    from scripts.periodic_one_electron import PeriodicOneElectron
    cell = _cell(lattice)
    n = cell.nao_nr()
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((2, n, n)) * 0.05
    P, W = a + a.T, b + b.T
    # positions outside the cell: the pair lists and Ewald wrap them
    shift = torch.as_tensor([7.0, -9.0, 3.0], dtype=torch.float64, device="cuda")
    one = PeriodicOneElectron(cell).set_geometry(torch.as_tensor(cell.atom_coords(), device="cuda") + shift)
    S, T, V = (m.cpu().numpy() for m in one.matrices())
    v_ref = np.asarray(pp_int.get_pp_nl(cell)).real
    np.testing.assert_allclose(S, cell.pbc_intor("int1e_ovlp", hermi=1), atol=1e-11)
    np.testing.assert_allclose(T, cell.pbc_intor("int1e_kin", hermi=1), atol=1e-10)
    np.testing.assert_allclose(V, v_ref[0] if v_ref.ndim == 3 else v_ref, atol=1e-10)
    g = {k: v.cpu().numpy() for k, v in one.gradients(torch.as_tensor(P, device="cuda"),
                                                      torch.as_tensor(W, device="cuda")).items()}
    ipkin = np.asarray(cell.pbc_intor("int1e_ipkin", comp=3))
    ipovlp = np.asarray(cell.pbc_intor("int1e_ipovlp", comp=3))
    kin, pulay = np.zeros((cell.natm, 3)), np.zeros((cell.natm, 3))
    for atom, (_, _, a0, a1) in enumerate(cell.aoslice_by_atom()):
        kin[atom] = -2.0 * np.einsum("xij,ij->x", ipkin[:, a0:a1], P[a0:a1])
        pulay[atom] = 2.0 * np.einsum("xij,ij->x", ipovlp[:, a0:a1], W[a0:a1])
    np.testing.assert_allclose(g["kinetic"], kin, atol=1e-10)
    np.testing.assert_allclose(g["pulay"], pulay, atol=1e-10)
    np.testing.assert_allclose(g["nonlocal_pp"], np.asarray(pp_int.vppnl_nuc_grad(cell, P)).reshape(-1, 3), atol=1e-10)
    e, ge = one.ewald()
    assert abs(e - cell.energy_nuc()) < 1e-9
    np.testing.assert_allclose(ge.cpu().numpy(), np.asarray(ewald_methods.ewald_nuc_grad(cell)), atol=1e-9)
