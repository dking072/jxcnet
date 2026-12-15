"""Value-only tile passes by scripts/tiled_symmetric_triton.py (features_pass kernel="triton", vjp_pass
operator="triton" with the fused scatter): the torch passes' density and operator to FP32 accuracy, also with two
slots of one AO in a tile (image-folded pairs)."""
import dataclasses

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


def _plan():
    from pyscf import gto
    from model.grids.ao import extract_basis
    from scripts.qm9_b97_tiled import build_plan, build_shell_table
    rng = np.random.default_rng(0)
    natm = 12
    pos = np.cumsum(rng.normal(1.4, 0.3, (natm, 3)) * [1.0, 0.5, 0.3], 0)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, pos)], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    basis = extract_basis(mol, dtype=torch.float64, device="cuda")
    positions = torch.as_tensor(pos, device="cuda")
    points = positions[torch.as_tensor(rng.integers(0, natm, 3000), device="cuda")] + \
        torch.as_tensor(rng.normal(0, 1.2, (3000, 3)), device="cuda")
    table = build_shell_table(basis, 1e-9, "cuda")
    return build_plan(points, positions, table, tile_points=128), points, positions, mol.nao


@pytest.mark.parametrize("duplicate", [False, True])
def test_density_and_operator_match_torch(duplicate, monkeypatch):
    from scripts.qm9_b97_tiled import TiledAOCache, features_pass, vjp_pass
    plan, points, positions, nao = _plan()
    if duplicate:
        monkeypatch.setenv("MLES_TILED_FOLD_ALWAYS", "1")
        batch = plan.batches[0]
        idx = batch.ao_index.clone()
        idx[:, 1] = idx[:, 0]
        plan.batches[0] = dataclasses.replace(batch, ao_index=idx)
    cache = TiledAOCache(plan, points, positions, 1e9, dtype=torch.float32, gradients=False,
                         eval_dtype=torch.float32)
    g = torch.Generator(device="cuda").manual_seed(1)
    c = torch.randn(nao, 9, generator=g, device="cuda", dtype=torch.float64) * 0.3
    p = c @ c.mT
    kw = dict(gradient=False, dtype=torch.float32, cache=cache)
    rho_t = features_pass(plan, p[None], points, positions, **kw)[0][0]
    rho_k = features_pass(plan, p[None], points, positions, kernel="triton", **kw)[0][0]
    assert float((rho_k - rho_t).abs().max()) <= 2e-6 * float(rho_t.abs().max())
    v = torch.randn(1, plan.points, generator=g, device="cuda", dtype=torch.float64)
    kw = dict(want_density=True, want_geometry=False, dtype=torch.float32, cache=cache, scatter="fused")
    op_t = vjp_pass(plan, p[None], points, positions, v, **kw)[0][0]
    op_k = vjp_pass(plan, p[None], points, positions, v, operator="triton", **kw)[0][0]
    assert torch.equal(op_k, op_k.mT)
    assert float((op_k - op_t).abs().max()) <= 2e-6 * float(op_t.abs().max())
