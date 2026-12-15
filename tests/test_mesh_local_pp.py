"""MeshHartree's linear (real-space spread) GTH local part against the dense structure-factor sum: V_loc(G) on the
mesh's half spectrum and the structure gradient at a random mesh density, with part-2 polynomials up to C_4, plus a
finite-difference check of the gradient; orthorhombic and triclinic cells (the dense sum against PySCF's GTH V_loc(G)
on a triclinic mesh)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


TRICLINIC = np.array([[4.1, 0.0, 0.0], [0.9, 4.3, 0.0], [-0.6, 0.8, 4.6]])


def _mesh(backend, mesh=(45, 49, 51), triton=None, lattice=None, cell_out=False):
    from pyscf.pbc import gto
    from model.grids.ao import extract_basis
    from scripts.periodic_mesh_hartree import MeshHartree
    cell = gto.Cell()
    cell.atom = "O 0.1 0.2 0.3; H 0.9 0.1 0.4; H -0.2 0.9 0.1; O 2.6 2.1 1.9; H 3.3 2.5 1.4; H 2.2 2.9 2.5"
    cell.a = np.diag([4.1, 4.4, 4.7]) if lattice is None else lattice
    cell.unit = "Angstrom"
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.verbose = 0
    cell.build()
    m = MeshHartree(extract_basis(cell, device="cuda"), cell.lattice_vectors(), list(mesh), local_pp_backend=backend,
                    spread_triton=triton)
    # O: two part-2 terms; H: C_1..C_4 (synthetic, to exercise the full polynomial)
    coeffs = [[-16.6, 2.5], [-4.2, 0.72, 0.31, -0.05]]
    kinds = [0 if cell.atom_pure_symbol(i) == "O" else 1 for i in range(cell.natm)]
    m.set_pseudo([cell.atom_charge(i) for i in range(cell.natm)], [0.247 if k == 0 else 0.2 for k in kinds],
                 [coeffs[k] for k in kinds])
    r = torch.as_tensor(cell.atom_coords(), device="cuda", dtype=torch.float64)
    return (m, r, cell) if cell_out else (m, r)


@pytest.mark.parametrize("triton,lattice", [(None, None), (False, None), (None, TRICLINIC)],
                         ids=["triton", "torch", "triclinic"])
def test_spread_matches_dense(triton, lattice):
    spread, r = _mesh("spread", triton=triton, lattice=lattice)
    dense, _ = _mesh("dense", lattice=lattice)
    assert spread.local_pp_spread and not dense.local_pp_spread
    spread._spread_setup()
    assert spread._spread["triton"] == (triton is None and lattice is None)    # general cells: torch spreading
    r = r + torch.tensor([7.9, -8.3, 0.0], device="cuda", dtype=torch.float64)    # outside the box: wrapping
    v_s, v_d = spread.local_pp_g(r), dense.local_pp_g(r)
    assert float((v_s - v_d).abs().max() / v_d.abs().max()) < 1e-11
    rho = torch.rand(int(np.prod(spread.mesh)), device="cuda", dtype=torch.float64)
    g_s = spread.local_pp_structure_gradient(rho, r)
    g_d = dense.local_pp_structure_gradient(rho, r)
    assert float((g_s - g_d).abs().max() / g_d.abs().max()) < 1e-10

    def energy(pos):
        v = torch.fft.irfftn(spread.local_pp_g(pos), s=spread.mesh).reshape(-1) / spread.dv
        return spread.dv * float(torch.dot(rho, v))
    step = 1e-4
    for atom, k in ((0, 0), (4, 2)):
        dr = torch.zeros_like(r)
        dr[atom, k] = step
        fd = (energy(r + dr) - energy(r - dr)) / (2 * step)
        assert abs(fd - float(g_s[atom, k])) < 1e-6 * max(1.0, abs(fd))


def test_auto_backend():
    odd, _ = _mesh("auto")
    even, _ = _mesh("auto", mesh=(44, 49, 51))
    assert odd.local_pp_spread and not even.local_pp_spread


def test_triclinic_dense_matches_pyscf():
    """V_loc(G) of a triclinic mesh (full-metric |G|, fractional phases) against PySCF's GTH local part."""
    from pyscf.pbc.gto import pseudo
    m, r, cell = _mesh("dense", mesh=(31, 33, 35), lattice=TRICLINIC, cell_out=True)
    pp = [cell._pseudo[cell.atom_pure_symbol(i)] for i in range(cell.natm)]
    m.set_pseudo([cell.atom_charge(i) for i in range(cell.natm)], [p[1] for p in pp], [p[3] for p in pp])
    mesh = m.mesh
    gv = cell.get_Gv(mesh)
    ref = -np.einsum("ij,ij->j", cell.get_SI(mesh=mesh), pseudo.get_vlocG(cell, gv)).reshape(mesh)
    lattice_shift = torch.tensor([2.0, -1.0, 1.0], dtype=torch.float64, device="cuda") @ m.cell     # wrapping
    ours = m.local_pp_g(r + lattice_shift).cpu().numpy()
    half = ref[:, :, :mesh[2] // 2 + 1]
    assert np.abs(ours - half).max() < 1e-11 * np.abs(half).max()
