"""Triton neighbour Becke (scripts/becke_triton.py, MLES_BECKE_TRITON=1): the candidate sets of AtomCells.query, and
weights and adjoints of the default FP32 path to FP32 accuracy against the FP64 partition."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


def _cluster():
    rng = np.random.default_rng(11)
    natm = 300
    positions = torch.as_tensor(rng.uniform(0.0, 30.0, (natm, 3)), dtype=torch.float32, device="cuda")
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    parent = torch.as_tensor(rng.integers(0, natm, 6000), device="cuda")
    points = positions[parent] + torch.as_tensor(rng.normal(0.0, 1.5, (6000, 3)), dtype=torch.float32, device="cuda")
    return positions, numbers, parent, points


def _run(monkeypatch, flag, dtype):
    from scripts import qm9_b97_tiled as tb
    monkeypatch.setenv("MLES_BECKE_TRITON", flag)
    positions, numbers, parent, points = _cluster()
    x = points.to(dtype).requires_grad_(True)
    r = positions.to(dtype).requires_grad_(True)
    w = tb.neighbour_becke(x, r, parent, cutoff_bohr=8.0, taper_bohr=2.0, numbers=numbers)
    bar = torch.randn(len(w), generator=torch.Generator("cuda").manual_seed(0), device="cuda").to(dtype)
    gx, gr = torch.autograd.grad((w * bar).sum(), (x, r))
    return w.detach(), gx, gr


def test_candidates_match_atom_cells():
    from scripts import becke_triton as bt
    from scripts import qm9_b97_tiled as tb
    positions, numbers, parent, points = _cluster()
    cells = tb.AtomCells(positions, 8.0)
    cand, count = bt.candidates(points, parent, cells)
    ref = cells.query(points, always=parent)
    mine = bt.padded(cand, count)
    assert torch.equal(ref[:, :mine.shape[1]], mine) and bool((ref[:, mine.shape[1]:] < 0).all())


def test_weights_and_adjoints(monkeypatch):
    w64, gx64, gr64 = _run(monkeypatch, "0", torch.float64)
    w32, gx32, gr32 = _run(monkeypatch, "0", torch.float32)
    wt, gxt, grt = _run(monkeypatch, "1", torch.float32)

    def err(a, b):
        return float((a.double() - b).abs().max() / b.abs().max())
    for mine, default, ref in ((wt, w32, w64), (gxt, gx32, gx64), (grt, gr32, gr64)):
        assert err(mine, ref) < max(4.0 * err(default, ref), 1e-6)
    assert float(wt.min()) >= 0.0 and float(wt.max()) <= 1.0 + 1e-6
