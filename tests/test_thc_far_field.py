"""The THC monopole far field (scripts/qm9_k_thc_farfield.py) on a synthetic chart (CPU, FP64): its energy is the
explicit monopole -sum_far s f g tr(M_A D M_B D) of the dense metrics M_A = C_A^T diag(a_A) C_A, its operator,
one-sided map and quadratic form are the derivatives of the same form, the MO-chart action matches the AO one, and
the first derivatives with respect to the chart, the duals and the positions (through the pair scalars) match
central finite differences of the energy recomputed with fresh eigen-factors."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.setdefault("MLES_K_COMPILE", "0")

NATM, POINTS = 24, 20
SETTINGS = SimpleNamespace(r_c=8.0, r_on=6.0, tol=1e-14)


def _base():
    from scripts.qm9_k_thc_linear import LinearKOptions, LinearKTopology, compress_columns
    rng = np.random.default_rng(0)
    positions = torch.as_tensor(np.cumsum(rng.normal(1.3, 0.2, (NATM, 3)) * [1.0, 0.3, 0.3], 0), dtype=torch.float64)
    numbers = [6 if i % 3 == 0 else 1 for i in range(NATM)]
    from pyscf import gto
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(numbers, positions.numpy())], unit="Bohr", basis="def2-svpd",
                spin=sum(numbers) % 2, verbose=0)
    ao_atom = torch.as_tensor(np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]))
    options = LinearKOptions(dtype=torch.float64, contraction="half", work_bytes=1 << 20, maximum_pair_chunk=7,
                             maximum_atom_chunk=5)
    top = LinearKTopology(numbers, positions, ao_atom, points_per_atom=POINTS, chart_cutoff_bohr=8.0,
                          pair_cutoff_bohr=14.0, support_radius_bohr=16.0, options=options, basis_name="def2-svpd")
    g = torch.Generator().manual_seed(1)
    chart = torch.randn(NATM, POINTS, top.L6, generator=g, dtype=torch.float64)
    keep = (torch.rand(NATM, top.L6, generator=g) > 0.35) & (top.loc6 < top.nao)
    # columns of atoms beyond the chart cutoff are exact zeros (the production owner taper): the half plan's AO unions
    # cover the chart neighbourhoods only
    owner = top.column_owner6
    keep &= (positions[:, None, :] - positions[owner]).norm(dim=-1) < 8.0
    chart = chart * keep[:, None, :]
    chart, loc6, order = compress_columns(chart, top.loc6, top.nao, 0.0)
    top = top.with_thc_columns(loc6, torch.gather(top.column_owner6, 1, order))
    coords = positions[:, None, :] + 0.8 * torch.randn(NATM, POINTS, 3, generator=g, dtype=torch.float64)
    raw = torch.rand(NATM, POINTS, generator=g, dtype=torch.float64) * 0.05 + 0.01
    dual = torch.randn(NATM, POINTS, generator=g, dtype=torch.float64) * 0.1
    return SimpleNamespace(top=top, positions=positions, chart=chart, coords=coords, raw=raw, dual=dual)


def _context(base, chart=None, dual=None, positions=None, far=True):
    """Near + far context; the pair tapers and scalars are functions of ``positions`` (differentiable)."""
    from scripts.qm9_k_thc_linear import LinearTHCContext
    from scripts.qm9_k_thc_farfield import FarField, split_far_pairs
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    chart = base.chart if chart is None else chart
    dual = base.dual if dual is None else dual
    positions = base.positions if positions is None else positions
    top = base.top
    r = (positions.index_select(0, top.left) - positions.index_select(0, top.right)).norm(dim=-1)
    taper = _c2_cutoff(r, 14.0, 0.75)
    field = None
    if far:
        near, taper, index, scale = split_far_pairs(top, positions, taper, SETTINGS)
        field = FarField(top.with_pair_subset(index), chart, dual, scale, SETTINGS)
        top = top.with_pair_subset(near)
    ctx = LinearTHCContext(top, chart, dual, base.coords, base.raw, taper, width_scale=0.5, cache_blocks=False)
    ctx.far = field
    return ctx


def _explicit_far(base, density, chart=None, dual=None, quadratic=False):
    """-sum over far pairs s f g tr(M_A D_AB M_B D_AB^T) with dense M_A (both orders for a general D when quadratic)."""
    from scripts.qm9_k_thc_farfield import bare_kernel, _smoothstep
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    chart = base.chart if chart is None else chart
    dual = base.dual if dual is None else dual
    top, pos = base.top, base.positions
    n = top.nao
    pad = torch.nn.functional.pad(density, (0, 1, 0, 1))
    m = torch.einsum("apl,ap,apm->alm", chart, dual, chart)
    total = torch.zeros((), dtype=torch.float64)
    for p in range(top.npairs):
        a, b = int(top.left[p]), int(top.right[p])
        r = (pos[a] - pos[b]).norm()
        if not r > SETTINGS.r_on:
            continue
        c = _c2_cutoff(r, 14.0, 0.75) * _smoothstep((r - SETTINGS.r_on) / (SETTINGS.r_c - SETTINGS.r_on)) * bare_kernel(r)
        la, lb = top.loc6[a], top.loc6[b]
        dab = pad[la][:, lb]
        total = total - c * torch.trace(m[a] @ dab @ m[b] @ dab.mT)
        if quadratic:
            dba = pad[lb][:, la]
            total = total - c * torch.trace(m[b] @ dba @ m[a] @ dba.mT)
    assert n == density.shape[0]
    return total


@pytest.fixture(scope="module")
def base():
    return _base()


def _densities(n, seed=2):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n, n, generator=g, dtype=torch.float64) * 0.1
    return 0.5 * (d + d.mT), torch.randn(n, n, generator=g, dtype=torch.float64) * 0.1


def test_far_energy_and_operators_are_the_monopole(base):
    from scripts.qm9_k_thc_farfield import far_apply, far_energy_operator
    ctx = _context(base)
    assert ctx.far is not None and ctx.far.npairs > 10 and ctx.topology.npairs > 10
    sym, gen = _densities(base.top.nao)
    e = far_apply(ctx.far, "energy", sym[None], ctx.chart, ctx.dual)[0]
    assert torch.allclose(e, _explicit_far(base, sym), rtol=1e-10, atol=1e-13)
    q = far_apply(ctx.far, "quadratic", gen[None], ctx.chart, ctx.dual)[0]
    assert torch.allclose(q, _explicit_far(base, gen, quadratic=True), rtol=1e-10, atol=1e-13)
    # operator = dE/dD, one-sided map: <G, K1(T)> = d/de q(T + e G) / 2 at e = 0 ... checked through the bilinear form
    _, f = far_energy_operator(ctx.far, sym[None])
    g2 = _densities(base.top.nao, seed=3)[0]
    h = 1e-4
    fd = (_explicit_far(base, sym + h * g2) - _explicit_far(base, sym - h * g2)) / (2 * h)
    assert torch.allclose((f[0] * g2).sum(), fd, rtol=1e-8, atol=1e-12)
    k1 = far_apply(ctx.far, "oriented", gen[None], ctx.chart, ctx.dual)[0]
    fdq = (_explicit_far(base, gen + h * g2, quadratic=True) - _explicit_far(base, gen - h * g2, quadratic=True)) / (2 * h)
    assert torch.allclose(2.0 * (k1 * g2).sum(), fdq, rtol=1e-8, atol=1e-12)


def test_near_plus_far_partition(base):
    """The switch splits each pair in the window between the near kernel and the monopole: near + far at a vanishing
    far window equals the full near context; the context's public energy includes the far term."""
    ctx = _context(base)
    sym, gen = _densities(base.top.nao)
    from scripts.qm9_k_thc_farfield import far_apply
    near_only = type(ctx)(ctx.topology, ctx.chart, ctx.dual, ctx.coords, ctx.raw, ctx.taper, width_scale=0.5,
                          cache_blocks=False)
    total = ctx.energy(sym)
    assert torch.allclose(total, near_only.energy(sym) + far_apply(ctx.far, "energy", sym[None], ctx.chart,
                                                                   ctx.dual)[0], rtol=1e-12, atol=1e-14)
    e2, f2 = ctx._single_operator_energy(sym, operator=True)
    assert torch.allclose(e2, total, rtol=1e-12, atol=1e-14)
    assert torch.allclose(f2, ctx.operator(sym), rtol=1e-10, atol=1e-13)
    from scripts.qm9_k_thc_linear import k_ground_and_operator
    e3, f3 = k_ground_and_operator(ctx, sym)
    assert torch.allclose(e3, total, rtol=1e-12, atol=1e-14) and torch.allclose(f3, f2, rtol=1e-10, atol=1e-13)


def test_mo_chart_action_includes_far_field(base):
    from scripts.qm9_k_thc_mo_tda import MOChartTDAExchange, with_far_field
    ctx = _context(base)
    n = base.top.nao
    g = torch.Generator().manual_seed(5)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    co, cv = q[:, :9], q[:, 9:]
    action = with_far_field(MOChartTDAExchange(ctx, co, cv, dtype=torch.float64), ctx, co, cv)
    x = torch.randn(2, 9, n - 9, generator=g, dtype=torch.float64)
    t = co[None] @ x @ cv.mT[None]
    ref = co.mT[None] @ ctx.oriented_operator(t) @ cv[None]
    assert torch.allclose(action(x), ref, rtol=1e-9, atol=1e-12)
    ref_s = co.mT[None] @ ctx._single_operator_energy(t + t.mT, operator=True)[1] @ cv[None]
    assert torch.allclose(action.symmetric(x), ref_s, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("quantity", ["energy", "quadratic", "operator", "ground_operator", "oriented"])
def test_far_geometry_derivatives_match_finite_differences(base, quantity):
    from scripts.qm9_k_thc_farfield import far_apply, far_ground_operator
    sym, gen = _densities(base.top.nao)
    cot = _densities(base.top.nao, seed=4)[0]

    def value(chart, dual, positions):
        ctx = _context(base, chart=chart, dual=dual, positions=positions)
        far = ctx.far
        if quantity == "energy":
            return far_apply(far, "energy", sym[None], chart, dual)[0]
        if quantity == "quadratic":
            return far_apply(far, "quadratic", gen[None], chart, dual)[0]
        if quantity == "operator":
            return (far_apply(far, "operator", sym[None], chart, dual)[0] * cot).sum()
        if quantity == "oriented":
            return (far_apply(far, "oriented", gen[None], chart, dual)[0] * gen.mT).sum()
        e, f = far_ground_operator(far, sym[None], chart, dual)
        return 0.7 * e[0] + (f[0] * cot).sum()

    chart = base.chart.clone().requires_grad_(True)
    dual = base.dual.clone().requires_grad_(True)
    positions = base.positions.clone().requires_grad_(True)
    grads = torch.autograd.grad(value(chart, dual, positions), (chart, dual, positions))
    g = torch.Generator().manual_seed(7)
    h = 1e-5
    for leaf, grad in zip((base.chart, base.dual, base.positions), grads):
        direction = torch.randn(leaf.shape, generator=g, dtype=torch.float64)
        if leaf is base.chart:
            direction = direction * (base.chart != 0)
        args = [base.chart, base.dual, base.positions]
        index = [base.chart is leaf, base.dual is leaf, base.positions is leaf].index(True)
        plus, minus = list(args), list(args)
        plus[index], minus[index] = leaf + h * direction, leaf - h * direction
        with torch.no_grad():
            fd = (value(*plus) - value(*minus)) / (2 * h)
        an = (grad * direction).sum()
        assert torch.allclose(an, fd, rtol=1e-6, atol=1e-10), (quantity, index, float(an), float(fd))


def test_far_field_variant_context(base):
    """linear_k_context_with_far_field re-splits the ground pair list: no far field gives the all-near context, another
    rule the explicit near + monopole split (the TDA kernel's MLES_K_FAR_FIELD_TDA)."""
    from scripts.qm9_k_thc_linear import LinearTHCContext, linear_k_context_with_far_field
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    config = dict(thc_pair_cutoff_angstrom=14.0 * 0.529177210903, thc_pair_onset_fraction=0.75)
    ctx = _context(base)
    sym, gen = _densities(base.top.nao)
    top = base.top
    r = (base.positions.index_select(0, top.left) - base.positions.index_select(0, top.right)).norm(dim=-1)
    full = LinearTHCContext(top, base.chart, base.dual, base.coords, base.raw, _c2_cutoff(r, 14.0, 0.75),
                            width_scale=0.5, cache_blocks=False)
    off = linear_k_context_with_far_field(ctx, base.positions, config, None)
    assert off.far is None and off.topology.npairs == top.npairs
    assert torch.allclose(off.energy(sym), full.energy(sym), rtol=1e-12, atol=1e-14)
    again = linear_k_context_with_far_field(off, base.positions, config, SETTINGS)
    assert torch.allclose(again.energy(sym), ctx.energy(sym), rtol=1e-12, atol=1e-14)
    assert torch.allclose(again.oriented_quadratic(gen), ctx.oriented_quadratic(gen), rtol=1e-12, atol=1e-14)


def test_factor_eigh_failure_falls_back_to_fp64(base, monkeypatch):
    """A batched GPU eigh that stops unconverged (FP32, zero-dual rows: RTX 5090 at 290 atoms) is retried in FP64: the
    same factors as the FP64 path."""
    from scripts import qm9_k_thc_farfield as ff
    reference = ff.monopole_factors(base.chart, base.dual, 1e-5, mode="gpu64")
    original, calls = ff._factor_block, []

    def failing(c, a, tol):
        calls.append(c.dtype)
        if c.dtype == torch.float32:
            raise torch.linalg.LinAlgError("linalg.eigh: the algorithm failed to converge")
        return original(c, a, tol)

    monkeypatch.setattr(ff, "_factor_block", failing)
    before = ff._FACTOR_RETRIES[0]
    u, lam, rank = ff.monopole_factors(base.chart, base.dual, 1e-5, mode="gpu32")
    assert torch.float32 in calls and torch.float64 in calls and ff._FACTOR_RETRIES[0] > before
    assert torch.equal(rank, reference[2])
    m = torch.einsum("arl,ar,arm->alm", u, lam, u)
    m_ref = torch.einsum("arl,ar,arm->alm", reference[0], reference[1], reference[0])
    assert torch.allclose(m, m_ref, rtol=1e-10, atol=1e-12)
