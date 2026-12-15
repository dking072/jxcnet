"""The sparse (CSR) tile AO screening of scripts/qm9_b97_tiled.build_plan gives exactly the plan of the dense masks."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("threshold", [1e-9, 1e-5])
def test_sparse_plan_matches_dense(threshold, monkeypatch):
    from pyscf import gto
    from model.grids.ao import extract_basis
    from scripts.qm9_b97_tiled import build_plan, build_shell_table
    rng = np.random.default_rng(0)
    natm = 30
    pos = np.cumsum(rng.normal(1.4, 0.3, (natm, 3)) * [1.0, 0.5, 0.3], 0)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, pos)], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    basis = extract_basis(mol, dtype=torch.float64, device="cpu")
    positions = torch.as_tensor(pos)
    points = positions[rng.integers(0, natm, 4000)] + torch.as_tensor(rng.normal(0, 1.5, (4000, 3)))
    table = build_shell_table(basis, threshold, "cpu")
    plans = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("MLES_TILED_PLAN_SPARSE", mode)
        plans[mode] = build_plan(points, positions, table, tile_points=64, tile_chunk=17)
    a, b = plans["0"], plans["1"]
    assert a.tiles == b.tiles and len(a.batches) == len(b.batches)
    assert torch.equal(a.local_ao, b.local_ao)
    for x, y in zip(a.batches, b.batches):
        assert torch.equal(x.points, y.points) and torch.equal(x.weight, y.weight)
        assert torch.equal(x.ao_index, y.ao_index) and torch.equal(x.ao_atom, y.ao_atom)
        assert len(x.slots) == len(y.slots) and all(torch.equal(u, v) for u, v in zip(x.slots, y.slots))
