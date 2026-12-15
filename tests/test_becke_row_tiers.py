"""Tiered row screening of the neighbour-list Becke partition (scripts/qm9_b97_tiled._becke_blocks,
MLES_BECKE_ROW_TIERS): the same partition weights and first derivatives as the all-row product formula (CPU, FP64,
a dense 3D cluster where a single row tier leaves many points to the all-row fallback)."""
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("MLES_BECKE_COMPILE", "0")


def _cluster():
    rng = np.random.default_rng(3)
    natm = 90
    positions = torch.as_tensor(rng.uniform(0.0, 16.0, (natm, 3)), dtype=torch.float64)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    parent = torch.as_tensor(rng.integers(0, natm, 3000))
    points = positions[parent] + torch.as_tensor(rng.normal(0.0, 1.2, (3000, 3)), dtype=torch.float64)
    return positions, numbers, parent, points


@pytest.mark.parametrize("tiers", ["4", "2,8"])
def test_row_tiers_match_all_rows(tiers, monkeypatch):
    from scripts import qm9_b97_tiled as tb
    positions, numbers, parent, points = _cluster()
    results = {}
    for name, rows, tier in (("all", 0, "0"), ("single", 6, "0"), ("tiered", 6, tiers)):
        monkeypatch.setenv("MLES_BECKE_ROW_TIERS", tier)
        x = points.clone().requires_grad_(True)
        r = positions.clone().requires_grad_(True)
        w = tb.neighbour_becke(x, r, parent, cutoff_bohr=40.0, taper_bohr=4.0, rows_per_point=rows, numbers=numbers)
        g = torch.Generator().manual_seed(0)
        bar = torch.randn(len(w), generator=g, dtype=torch.float64)
        gx, gr = torch.autograd.grad((w * bar).sum(), (x, r))
        results[name] = (w.detach(), gx, gr)
    for name in ("single", "tiered"):
        for a, b in zip(results[name], results["all"]):
            assert torch.allclose(a, b, rtol=1e-10, atol=1e-11), name
    # the tiers take points away from the all-row fallback
    monkeypatch.setenv("MLES_BECKE_ROW_TIERS", tiers)
    a_elem, index = tb.element_a_table(numbers)
    elem = torch.as_tensor([index[int(v)] for v in numbers])
    cand = tb.AtomCells(positions, 40.0).query(points, always=parent)
    blocks = tb._becke_blocks(points, positions, cand, a_elem.to(positions), elem, 3, (40.0, 4.0), 6)
    fallback = sum(len(i) for i, r in blocks if r is None)
    monkeypatch.setenv("MLES_BECKE_ROW_TIERS", "0")
    single = tb._becke_blocks(points, positions, cand, a_elem.to(positions), elem, 3, (40.0, 4.0), 6)
    fallback_single = sum(len(i) for i, r in single if r is None)
    assert fallback < fallback_single and fallback_single > 0
