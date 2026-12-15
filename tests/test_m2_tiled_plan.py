"""scripts/m2_tiled_plan.build_plan (the M2 runtime's batch-at-once plan tables) gives exactly the plan of
scripts/qm9_b97_tiled.build_plan, with the dense masks and with the CSR lists, and batch widths that differ by group."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("threshold", [1e-9, 1e-5])
@pytest.mark.parametrize("sparse", ["0", "1"])
def test_m2_plan_matches_build_plan(threshold, sparse, monkeypatch):
    from pyscf import gto
    from model.grids.ao import extract_basis
    from scripts.m2_tiled_plan import build_plan as m2_build_plan, plans_equal
    from scripts.qm9_b97_tiled import build_plan, build_shell_table
    rng = np.random.default_rng(0)
    natm = 30
    pos = np.cumsum(rng.normal(1.4, 0.3, (natm, 3)) * [1.0, 0.5, 0.3], 0)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, pos)], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    basis = extract_basis(mol, dtype=torch.float64, device=dev)
    positions = torch.as_tensor(pos, device=dev)
    points = positions[torch.as_tensor(rng.integers(0, natm, 4000), device=dev)] + \
        torch.as_tensor(rng.normal(0, 1.5, (4000, 3)), device=dev)
    table = build_shell_table(basis, threshold, dev)
    monkeypatch.setenv("MLES_TILED_PLAN_SPARSE", sparse)
    kw = dict(tile_points=64, tile_chunk=17, batch_elements=1 << 16, max_batch_tiles=7)
    a = build_plan(points, positions, table, **kw)
    b = m2_build_plan(points, positions, table, min_batch_tiles=1, **kw)
    assert len(a.batches) > 3
    ok, why = plans_equal(a, b)
    assert ok, why
    for x in b.batches:
        assert x.ao_index.is_contiguous() and x.ao_atom.is_contiguous() and all(s.is_contiguous() for s in x.slots)
        for v in [x.ao_index, x.ao_atom] + list(x.slots):          # aligned views, never at offset 0 / 1
            assert v.storage_offset() >= 16 and v.storage_offset() % 16 == 0
    # the default plan: no 1-tile batch where a neighbour can give one; the same tiles with the same tables
    singles = 0
    for n_points in range(4000, 3000, -61):
        pts = points[:n_points]
        a = build_plan(pts, positions, table, **kw)
        c = m2_build_plan(pts, positions, table, **kw)
        singles += any(x.points.shape[0] == 1 for x in a.batches)
        assert all(x.points.shape[0] >= 2 for x in c.batches)
        assert sum(x.points.shape[0] for x in c.batches) == a.tiles

        def per_tile(plan):
            out = {}
            for x in plan.batches:
                for i in range(x.points.shape[0]):
                    ao = x.ao_index[i][x.ao_atom[i] < table.natm]
                    out[int(x.points[i, 0])] = (sorted(ao.tolist()), x.points[i].tolist(), x.weight[i].tolist())
            return out
        assert per_tile(a) == per_tile(c)
    assert singles                                                      # the case occurred
