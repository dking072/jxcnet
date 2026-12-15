"""General (non-orthogonal) cells in the M2 runtime components against dense references:

* MeshHartree's Hartree energy and AO operator on a small triclinic cell (diffuse AOs meet their own images inside a
  tile: the operator's upper-triangle scatter must count those folded diagonal pairs twice) against lattice-summed
  PySCF AO values on the same mesh, FFT Poisson and a dense projection;
* the AO-basis point exchange (scripts/periodic_ao_exchange.py, torch FP64 and Triton FP32 kernels) against a dense
  sum over all point pairs at their exact nearest image, energy and operator, in a hexagonal-like triclinic cell."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

TRICLINIC = np.array([[4.6, 0.0, 0.0], [1.2, 4.5, 0.0], [-0.8, 0.9, 4.9]])


def _cell(lattice, basis="gth-dzvp"):
    from pyscf.pbc import gto
    cell = gto.Cell()
    cell.atom = "O 0.1 0.2 0.3; H 0.9 0.1 0.4; H -0.2 0.9 0.1; O 2.6 2.1 1.9; H 3.3 2.5 1.4; H 2.2 2.9 2.5"
    cell.a = lattice
    cell.unit = "Angstrom"
    cell.basis = basis
    cell.pseudo = "gth-pbe"
    cell.precision = 1e-12
    cell.verbose = 0
    return cell.build()


def test_triclinic_mesh_hartree_against_dense():
    from pyscf.pbc import tools
    from model.grids.ao import extract_basis
    from scripts.periodic_mesh_hartree import MeshHartree
    cell = _cell(TRICLINIC)
    mesh = (37, 35, 39)
    n = cell.nao_nr()
    a = np.random.default_rng(4).standard_normal((n, n)) * 0.02
    P = a @ a.T + np.eye(n) * 0.05
    coords = cell.gen_uniform_grids(mesh)
    ao = np.asarray(cell.pbc_eval_gto("GTOval_sph", coords))
    rho = np.einsum("gi,ij,gj->g", ao, P, ao, optimize=True)
    v = tools.ifft(tools.get_coulG(cell, mesh=mesh) * tools.fft(rho, mesh), mesh).real
    dv = cell.vol / np.prod(mesh)
    j_ref = ao.T @ (v[:, None] * ao) * dv
    e_ref = 0.5 * float(np.einsum("ij,ij", P, j_ref))
    m = MeshHartree(extract_basis(cell, device="cuda"), cell.lattice_vectors(), mesh, ao_threshold=1e-12,
                    dtype=torch.float64)
    shift = torch.tensor([2.0, -1.0, 1.0], dtype=torch.float64, device="cuda") @ m.cell     # a lattice vector
    out = m.evaluate(torch.as_tensor(P, device="cuda"), torch.as_tensor(cell.atom_coords(), device="cuda") + shift)
    assert abs(out["energy"] - e_ref) < 1e-9 * abs(e_ref)
    np.testing.assert_allclose(out["operator"].cpu().numpy(), j_ref, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["torch-fp64", "triton-fp32"])
def test_ao_exchange_general_cell_against_dense(dtype):
    from model.grids.ao import extract_basis
    from model.periodic.periodic_lattice import inscribed_radius, nearest_image
    from scripts.periodic_ao_exchange import ao_exchange, build_ao_exchange_plan
    from scripts.periodic_point_exchange import _g_truncated
    from scripts.qm9_b97_tiled import build_shell_table
    from scripts.w64_tiled_xc import extend_table, periodic_extension
    lattice = np.array([[5.1, 0.0, 0.0], [-2.3, 4.6, 0.0], [0.7, -0.5, 5.3]])
    cell = _cell(lattice, basis="gth-szv")
    lat = torch.as_tensor(cell.lattice_vectors(), dtype=torch.float64, device="cuda")
    cutoff = 0.95 * inscribed_radius(cell.lattice_vectors())
    opts = dict(alpha=0.4, width=0.25, rc=6.0 / 0.529177210903, cutoff=cutoff, taper=1.0)
    rng = np.random.default_rng(5)
    npts = 1536
    x = torch.as_tensor(rng.random((npts, 3)) @ cell.lattice_vectors(), device="cuda")
    w = torch.as_tensor(rng.random(npts) * 0.05 + 0.01, device="cuda")
    pos = torch.as_tensor(cell.atom_coords(), dtype=torch.float64, device="cuda")
    parent, shift = periodic_extension(pos, lat, 16.0)
    ext = pos[parent] + shift
    table = extend_table(build_shell_table(extract_basis(cell, device="cuda"), 1e-12, torch.device("cuda")), parent)
    plan = build_ao_exchange_plan(x, w, ext, table, lat, opts, tile_points=64, chunk_tiles=8, dtype=dtype)
    n = cell.nao_nr()
    a = rng.standard_normal((n, n)) * 0.1
    D = torch.as_tensor(a + a.T, device="cuda")
    energy, (op,) = ao_exchange(plan, [D], dict(backend="triton" if dtype == torch.float32 else "torch",
                                                rho_precision="ieee", action_precision="ieee"))
    # dense reference: lattice-summed AO values (PySCF), every pair at its exact nearest image
    phi = torch.as_tensor(np.asarray(cell.pbc_eval_gto("GTOval_sph", x.cpu().numpy())), device="cuda")
    rho = phi @ D @ phi.mT
    r = nearest_image(x[:, None] - x[None], cell.lattice_vectors()).norm(dim=-1).clamp_min(1e-12)
    s = opts["width"] * w.pow(1.0 / 3.0)
    k = (2.0 * (s[:, None] ** 2 + s[None] ** 2)).rsqrt()
    t = ((r - (cutoff - 1.0)) / 1.0).clamp(0.0, 1.0)
    g = _g_truncated(r, k, opts["rc"]) * (1.0 - t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)) * w[:, None] * w[None]
    e_ref = -0.25 * opts["alpha"] * float((g * rho * rho).sum())
    op_ref = -0.5 * opts["alpha"] * phi.mT @ (g * rho) @ phi
    tol = 1e-10 if dtype == torch.float64 else 2e-5
    assert abs(float(energy[0]) - e_ref) < tol * abs(e_ref)
    assert float((op - op_ref).abs().max()) < tol * float(op_ref.abs().max())


@pytest.mark.parametrize("roks", [False, True], ids=["closed", "roks"])
def test_ao_exchange_backward_split_matches_fused_and_fp64(roks):
    """The backward sweep's split Triton kernels (rows kernel + per-column-tile owner kernel, options backward="split",
    default) against the fused kernel and the FP64 torch path: kernel bars, dE/dPhi and the open point bars."""
    from model.grids.ao import extract_basis
    from model.periodic.periodic_lattice import inscribed_radius
    from scripts.periodic_ao_exchange import _backward_sweep, _options, build_ao_exchange_plan
    from scripts.qm9_b97_tiled import build_shell_table
    from scripts.w64_tiled_xc import extend_table, periodic_extension
    lattice = np.array([[5.1, 0.0, 0.0], [-2.3, 4.6, 0.0], [0.7, -0.5, 5.3]])
    cell = _cell(lattice, basis="gth-szv")
    lat = torch.as_tensor(cell.lattice_vectors(), dtype=torch.float64, device="cuda")
    cutoff = 0.95 * inscribed_radius(cell.lattice_vectors())
    opts = dict(alpha=0.4, width=0.25, rc=6.0 / 0.529177210903, cutoff=cutoff, taper=1.0, rho_precision="ieee",
                action_precision="ieee")
    rng = np.random.default_rng(7)
    npts = 1536
    x = torch.as_tensor(rng.random((npts, 3)) @ cell.lattice_vectors(), device="cuda")
    w = torch.as_tensor(rng.random(npts) * 0.05 + 0.01, device="cuda")
    pos = torch.as_tensor(cell.atom_coords(), dtype=torch.float64, device="cuda")
    parent, shift = periodic_extension(pos, lat, 16.0)
    ext = pos[parent] + shift
    table = extend_table(build_shell_table(extract_basis(cell, device="cuda"), 1e-12, torch.device("cuda")), parent)
    n = cell.nao_nr()
    a = rng.standard_normal((n, n)) * 0.1
    D = torch.as_tensor(a + a.T, device="cuda")
    y = torch.as_tensor(rng.standard_normal((npts, 2)) * 0.3, device="cuda")
    out = {}
    for name, dtype, extra in (("fp64", torch.float64, dict(backend="torch")), ("fused", torch.float32,
                               dict(backward="fused")), ("split", torch.float32, dict(backward="split"))):
        plan = build_ao_exchange_plan(x, w, ext, table, lat, opts, tile_points=64, chunk_tiles=8, dtype=dtype)
        o, lengths = _options(plan, dict(opts, **extra))
        yo = (y.to(dtype)[plan.tile_index] * plan.tile_valid[..., None].to(dtype)).contiguous() if roks else None
        with torch.no_grad():
            out[name] = _backward_sweep(plan, D, 1.0, o, lengths, roks_open=yo)

    def err(a_, b_):
        return float((a_.double() - b_.double()).abs().max() / b_.double().abs().max())
    for k in (0, 1) + ((3,) if roks else ()):
        e_split, e_fused = err(out["split"][k], out["fp64"][k]), err(out["fused"][k], out["fp64"][k])
        assert e_split < max(3.0 * e_fused, 1e-6), (k, e_split, e_fused)
    for ps, pf, p64 in zip(out["split"][2], out["fused"][2], out["fp64"][2]):
        assert err(ps, p64) < max(3.0 * err(pf, p64), 1e-6)
