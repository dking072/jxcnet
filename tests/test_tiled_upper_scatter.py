"""The upper-triangle operator scatter of scripts/qm9_b97_tiled.vjp_pass (MLES_TILED_UPPER_SCATTER, default) gives the
full-block scatter's operator, also when a tile holds two slots of one AO (periodic images: the folded diagonal pairs,
weight 2) and with the cached scatter indices (index_cache) of repeated SCF builds."""
import dataclasses

import numpy as np
import pytest
import torch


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
    basis = extract_basis(mol, dtype=torch.float64, device="cpu")
    positions = torch.as_tensor(pos)
    points = positions[rng.integers(0, natm, 1500)] + torch.as_tensor(rng.normal(0, 1.2, (1500, 3)))
    table = build_shell_table(basis, 1e-9, "cpu")
    return build_plan(points, positions, table, tile_points=64, tile_chunk=7), points, positions


@pytest.mark.parametrize("duplicate", [False, True])
def test_upper_scatter_matches_full_block(duplicate, monkeypatch):
    from scripts.qm9_b97_tiled import vjp_pass
    plan, points, positions = _plan()
    if duplicate:              # a second slot of one AO in every tile of the first batch (an image of it)
        # (an image-extended periodic table has more AO slots than AOs and takes the fold path by itself; this
        # molecular table with a hand-made duplicate needs it forced)
        monkeypatch.setenv("MLES_TILED_FOLD_ALWAYS", "1")
        batch = plan.batches[0]
        idx = batch.ao_index.clone()
        idx[:, 1] = idx[:, 0]
        plan.batches[0] = dataclasses.replace(batch, ao_index=idx)
    g = torch.Generator().manual_seed(3)
    a = torch.randn(1, plan.points, generator=g, dtype=torch.float64)
    b = torch.randn(1, 3, plan.points, generator=g, dtype=torch.float64)
    out = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("MLES_TILED_UPPER_SCATTER", mode)
        cache = {}
        first = vjp_pass(plan, [], points, positions, a, b, want_density=True, want_geometry=False,
                         dtype=torch.float64, index_cache=cache)[0][0]
        again = vjp_pass(plan, [], points, positions, a, b, want_density=True, want_geometry=False,
                         dtype=torch.float64, index_cache=cache)[0][0]           # the cached indices
        assert torch.allclose(first, again, rtol=0, atol=1e-13)
        out[mode] = first
    assert torch.allclose(out["1"], out["0"], rtol=1e-12, atol=1e-13)


def test_image_tables_take_the_fold_path():
    """A periodic (image-extended) shell table has more AO slots than AOs; a molecular one does not."""
    from scripts.qm9_b97_tiled import _table_has_images
    from scripts.w64_tiled_xc import extend_table
    plan, _, _ = _plan()
    table = plan.table
    assert not _table_has_images(table)
    parent = torch.cat((torch.arange(table.natm), torch.tensor([0, 1])))     # two image atoms of atoms 0 and 1
    assert _table_has_images(extend_table(table, parent))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("duplicate", [False, True])
def test_fused_scatter_matches_torch_scatter(duplicate, monkeypatch):
    """vjp_pass / b97_pass with scatter="fused" (scripts/tiled_scatter_triton.py, FP32 tile GEMMs on CUDA) give the
    torch scatter's operators: the same FP64 sums up to the order of the atomic adds."""
    from scripts.qm9_b97_tiled import b97_pass, vjp_pass
    from scripts.w64_tiled_xc import PBEh40SemilocalPoints
    plan, points, positions = _plan()
    if duplicate:
        monkeypatch.setenv("MLES_TILED_FOLD_ALWAYS", "1")
        batch = plan.batches[0]
        idx = batch.ao_index.clone()
        idx[:, 1] = idx[:, 0]
        plan.batches[0] = dataclasses.replace(batch, ao_index=idx)
    dev = torch.device("cuda")

    def move(x):
        if torch.is_tensor(x):
            return x.to(dev)
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return dataclasses.replace(x, **{f.name: move(getattr(x, f.name)) for f in dataclasses.fields(x)})
        if isinstance(x, list):
            return [move(v) for v in x]
        return x
    plan = move(plan)
    points, positions = points.to(dev), positions.to(dev)
    g = torch.Generator().manual_seed(4)
    a = torch.randn(3, plan.points, generator=g, dtype=torch.float64).to(dev)
    b = torch.randn(3, 3, plan.points, generator=g, dtype=torch.float64).to(dev)
    ref = vjp_pass(plan, [], points, positions, a, b, want_density=True, want_geometry=False, dtype=torch.float32)[0]
    new = vjp_pass(plan, [], points, positions, a, b, want_density=True, want_geometry=False, dtype=torch.float32,
                   scatter="fused")[0]
    for r, n in zip(ref, new):
        assert torch.allclose(n, r, rtol=1e-12, atol=1e-12 * float(r.abs().max()))
    nao = plan.table.nao
    c = torch.randn(nao, 5, generator=g, dtype=torch.float64).to(dev) * 0.3
    density = 2.0 * c @ c.mT
    weights = torch.rand(plan.points, generator=g, dtype=torch.float64).to(dev)
    out = [b97_pass(plan, density, points, weights, positions, PBEh40SemilocalPoints(), 0.0, operator=True,
                    dtype=torch.float32, scatter=s)["operator"] for s in (None, "fused")]
    assert torch.allclose(out[1], out[0], rtol=1e-12, atol=1e-12 * float(out[0].abs().max()))
