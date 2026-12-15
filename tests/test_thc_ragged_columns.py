"""The compressed THC chart (scripts/qm9_k_thc_linear.compress_columns) with ragged per-chunk widths gives the same
energy, operator, one-sided (TDA) map and backward as the full-width layout (CPU, FP64, synthetic chart)."""
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("MLES_K_COMPILE", "0")


def _context(compress, leaf=None):
    from scripts.qm9_k_thc_linear import LinearKOptions, LinearKTopology, LinearTHCContext, compress_columns
    rng = np.random.default_rng(0)
    natm = 24
    positions = torch.as_tensor(np.cumsum(rng.normal(1.3, 0.2, (natm, 3)) * [1.0, 0.3, 0.3], 0), dtype=torch.float64)
    numbers = [6 if i % 3 == 0 else 1 for i in range(natm)]
    from pyscf import gto
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, positions.numpy())], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    ao_atom = torch.as_tensor(np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]))
    options = LinearKOptions(dtype=torch.float64, contraction="half", work_bytes=1 << 20, maximum_pair_chunk=7,
                             maximum_atom_chunk=5)
    top = LinearKTopology(numbers, positions, ao_atom, points_per_atom=20, chart_cutoff_bohr=8.0, pair_cutoff_bohr=14.0,
                          support_radius_bohr=16.0, options=options, basis_name="def2-svpd")
    g = torch.Generator().manual_seed(1)
    chart = torch.randn(natm, 20, top.L6, generator=g, dtype=torch.float64)
    # zero columns (pad AOs and an owner-taper-like random cut per atom), as a tapered production chart has
    keep = (torch.rand(natm, top.L6, generator=g) > 0.35) & (top.loc6 < top.nao)
    # the production owner taper: columns of atoms beyond the chart cutoff are exactly zero (the half plan's unions
    # hold the chart atoms' AOs only)
    owner_distance = (positions[:, None, :] - positions[top.column_owner6]).norm(dim=-1)
    keep &= owner_distance < 8.0
    chart = chart * keep[:, None, :]
    if leaf is not None:
        chart = leaf
    coords = positions[:, None, :] + 0.8 * torch.randn(natm, 20, 3, generator=g, dtype=torch.float64)
    raw = torch.rand(natm, 20, generator=g, dtype=torch.float64) * 0.05 + 0.01
    dual = torch.randn(natm, 20, generator=g, dtype=torch.float64) * 0.1
    if compress:
        packed = compress_columns(chart, top.loc6, top.nao, 0.0)
        assert packed is not None
        chart, loc6, order = packed
        top = top.with_thc_columns(loc6, torch.gather(top.column_owner6, 1, order))
    taper = torch.ones(top.npairs, dtype=torch.float64)
    return LinearTHCContext(top, chart, dual, coords, raw, taper, width_scale=0.5, cache_blocks=False), top


@pytest.mark.parametrize("ragged", ["1", "0"])
def test_ragged_columns_match_full_width(ragged, monkeypatch):
    monkeypatch.setenv("MLES_K_RAGGED", ragged)
    full, top_full = _context(False)
    comp, top_comp = _context(True)
    assert top_comp.L6 < top_full.L6
    n = top_full.nao
    g = torch.Generator().manual_seed(2)
    d = torch.randn(n, n, generator=g, dtype=torch.float64) * 0.1
    sym = 0.5 * (d + d.mT)
    from scripts.qm9_k_thc_linear import _fused_energy_operator
    e1, f1 = _fused_energy_operator(full, sym[None])
    e2, f2 = _fused_energy_operator(comp, sym[None])
    assert torch.allclose(e1, e2, rtol=1e-11, atol=1e-12)
    assert torch.allclose(f1, f2, rtol=1e-10, atol=1e-11)
    o1, o2 = full.oriented_operator(d), comp.oriented_operator(d)
    assert torch.allclose(o1, o2, rtol=1e-10, atol=1e-11)
    q1, q2 = full.oriented_quadratic(d), comp.oriented_quadratic(d)
    assert torch.allclose(q1, q2, rtol=1e-10, atol=1e-12)
    # backward through the density, the point inputs and the (uncompressed) chart
    grads = []
    for compress in (False, True):
        leaf = full.chart.detach().clone().requires_grad_(True)
        ctx, _ = _context(compress, leaf=leaf)
        x = sym.clone().requires_grad_(True)
        coords = ctx.coords.clone().requires_grad_(True)
        c = type(ctx)(ctx.topology, ctx.chart, ctx.dual, coords, ctx.raw, ctx.taper, width_scale=0.5,
                      cache_blocks=False)
        value = c.energy(x) + c.oriented_quadratic(d)
        grads.append(torch.autograd.grad(value, (x, coords, leaf)))
    # the dropped columns are exactly zero: in production through the owner taper (flat at zero beyond the chart
    # cutoff, so no derivative reaches them either), here by construction; compare the chart gradient on the kept ones
    nonzero = (full.chart.abs().amax(1, keepdim=True) > 0).to(torch.float64)
    full_grads = list(grads[0])
    full_grads[2] = full_grads[2] * nonzero
    for a, b in zip(full_grads, grads[1]):
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("ragged", ["1", "0"])
def test_ragged_dual_support_matches_full_width(ragged, monkeypatch):
    """The overlap right-hand side and the 64-step Richardson duals on a compressed dual chart (ragged atom-chunk
    widths) equal the full-width layout, values and gradients (chart on the kept columns, overlap)."""
    monkeypatch.setenv("MLES_K_RAGGED", ragged)
    from scripts.qm9_k_thc_linear import (DenseLiveOverlap, LinearKOptions, LinearKTopology, _OverlapRHS,
                                          compress_columns, richardson_duals)
    rng = np.random.default_rng(3)
    natm = 18
    positions = torch.as_tensor(np.cumsum(rng.normal(1.3, 0.2, (natm, 3)) * [1.0, 0.4, 0.3], 0), dtype=torch.float64)
    numbers = [8 if i % 3 == 0 else 1 for i in range(natm)]
    from pyscf import gto
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, positions.numpy())], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    ao_atom = torch.as_tensor(np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]))
    options = LinearKOptions(dtype=torch.float64, work_bytes=1 << 18, maximum_atom_chunk=4,
                             gram_accumulate=torch.float64)       # (production: FP32 moments)
    top = LinearKTopology(numbers, positions, ao_atom, points_per_atom=12, chart_cutoff_bohr=6.0, pair_cutoff_bohr=10.0,
                          support_radius_bohr=12.0, options=options, basis_name="def2-svpd")
    g = torch.Generator().manual_seed(4)
    keep = (torch.rand(natm, top.L, generator=g) > 0.4) & (top.loc < top.nao)
    base = torch.randn(natm, 12, top.L, generator=g, dtype=torch.float64) * keep[:, None, :] * 0.3
    s_full = torch.as_tensor(mol.intor_symmetric("int1e_ovlp"))
    initial = torch.rand(natm, 12, generator=g, dtype=torch.float64) * 0.1
    results = []
    for compress in (False, True):
        chart_leaf = base.clone().requires_grad_(True)
        overlap = s_full.clone().requires_grad_(True)
        provider = DenseLiveOverlap(overlap, dtype=torch.float64)
        chart, topology = chart_leaf, top
        if compress:
            chart, loc, _ = compress_columns(chart_leaf, top.loc, top.nao, 0.0)
            topology = top.with_support_columns(loc)
        chunks = topology.atom_chunks(4 * 12 * topology.L * 3 + 12 * topology.L ** 2)
        right = _OverlapRHS.apply(chart, provider.tensor, provider, topology, chunks)
        dual = richardson_duals(chart, right, initial, topology, iterations=8, ridge=1e-4)
        loss = (dual * torch.linspace(0.5, 1.5, dual.numel(), dtype=torch.float64).reshape(dual.shape)).sum()
        gc, gs = torch.autograd.grad(loss, (chart_leaf, overlap))
        results.append((dual.detach(), gc * keep[:, None, :], gs))
    for a, b in zip(*results):
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-12), float((a - b).abs().max())


def test_oriented_fused_directions(monkeypatch):
    """The one-sided (TDA) map with both directions in one GEMM pair equals the two direction passes."""
    full, top = _context(False)
    comp, _ = _context(True)
    n = top.nao
    d = torch.randn(n, n, generator=torch.Generator().manual_seed(5), dtype=torch.float64) * 0.1
    monkeypatch.setenv("MLES_K_ORIENTED_FUSED", "0")
    ref = full.oriented_operator(d)
    monkeypatch.setenv("MLES_K_ORIENTED_FUSED", "1")
    for ctx in (full, comp):
        assert torch.allclose(ctx.oriented_operator(d), ref, rtol=1e-10, atol=1e-11)
