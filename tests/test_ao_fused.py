"""MLES_AO_FUSED=1 (scripts/qm9_b97_tiled._all_groups: all shell groups of a batch in one compiled function, the
spherical transform as a fused sum) gives eval_batch_ao's AO values, gradients and Hessians (the M2 runtime's
setting; M1 keeps the per-group kernels)."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_ao_matches_group_kernels(dtype, monkeypatch):
    from pyscf import gto
    from model.grids.ao import extract_basis
    from scripts.qm9_b97_tiled import build_plan, build_shell_table, eval_batch_ao
    rng = np.random.default_rng(1)
    natm = 9
    pos = np.cumsum(rng.normal(1.5, 0.3, (natm, 3)) * [1.0, 0.6, 0.4], 0)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, pos)], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    dev = torch.device("cuda")
    basis = extract_basis(mol, dtype=torch.float64, device=dev)
    positions = torch.as_tensor(pos, device=dev)
    points = positions[torch.as_tensor(rng.integers(0, natm, 900), device=dev)] + \
        torch.as_tensor(rng.normal(0, 1.0, (900, 3)), device=dev)
    table = build_shell_table(basis, 1e-8, dev)
    plan = build_plan(points, positions, table, tile_points=64)
    x, r = points.to(dtype), positions.to(dtype)
    tol = 2e-6 if dtype == torch.float32 else 1e-12
    for gradient, hessian in ((False, False), (True, False), (True, True)):
        monkeypatch.setenv("MLES_AO_FUSED", "0")
        ref = [eval_batch_ao(b, table, x, r, gradient=gradient, hessian=hessian) for b in plan.batches]
        monkeypatch.setenv("MLES_AO_FUSED", "1")
        new = [eval_batch_ao(b, table, x, r, gradient=gradient, hessian=hessian) for b in plan.batches]
        for a, b in zip(ref, new):
            for u, v in zip(a, b):
                assert (u is None) == (v is None)
                if u is not None:
                    assert u.shape == v.shape
                    assert float((u - v).abs().max()) <= tol * float(u.abs().max())
