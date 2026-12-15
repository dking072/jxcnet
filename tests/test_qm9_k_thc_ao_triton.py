"""Fused AO-form THC pair kernels (scripts/qm9_k_thc_ao_triton.py) against torch references on random pair chunks:
the coupled action with its pair energies, the update scatter, gamma and the chart cotangent, on plain and padded
charts (an unaligned L6), IEEE and tf32x3 dots."""
import pytest
import torch

ao = pytest.importorskip("scripts.qm9_k_thc_ao_triton")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or ao.triton is None, reason="needs CUDA + Triton")


def _chunk(seed=0, natm=4, points=70, l6=37, width=29, npairs=5, nrows=50):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = dict(device="cuda", dtype=torch.float32)
    chart = torch.randn(natm, points, l6, generator=g, **dev)
    right = torch.randint(0, natm, (npairs,), generator=g, device="cuda")
    y = torch.randn(nrows, points, generator=g, **dev)
    rows = torch.stack([torch.randperm(nrows, generator=g, device="cuda")[:width] for _ in range(npairs)])
    coupling = torch.randn(npairs, points, points, generator=g, **dev)
    scale = torch.rand(npairs, generator=g, **dev) + 0.5
    return chart, right, y, rows, coupling, scale, width


def _gamma_ref(chart, right, y, rows, width):
    c = chart[right, :, :width].double()                       # [np, P, w]
    return torch.einsum("pmk,pkn->pmn", c, y.double()[rows])     # [np, P, P]


@pytest.mark.parametrize("precision", ["ieee", "tf32x3"])
@pytest.mark.parametrize("pad", [False, True])
def test_action_energy_update(precision, pad):
    chart, right, y, rows, coupling, scale, width = _chunk()
    kchart = ao.padded_chart(chart) if pad else chart
    if pad:
        assert kchart.shape[2] % 16 == 0 and torch.equal(kchart[:, :, :chart.shape[2]], chart)
    gamma = _gamma_ref(chart, right, y, rows, width)
    ref_action = scale.double()[:, None, None] * gamma * coupling.double().transpose(1, 2)
    ref_energy = (gamma * coupling.double().transpose(1, 2) * gamma).sum((1, 2))
    energy = torch.zeros(len(right), dtype=torch.float64, device="cuda")
    action = ao.pair_action(kchart, right, y, rows.flatten().contiguous(), coupling, scale, width, precision,
                            energy=energy)
    tol = 2e-5 if precision == "ieee" else 1e-4
    assert float((action.double() - ref_action).norm() / ref_action.norm()) < tol
    assert float((energy - ref_energy).abs().max() / ref_energy.abs().max()) < tol
    ws = torch.zeros_like(y)
    ao.pair_update(kchart, right, action, rows.flatten().contiguous(), ws, width, precision)
    ref_ws = torch.zeros_like(y, dtype=torch.float64)
    for p in range(len(right)):
        ref_ws.index_add_(0, rows[p], chart[right[p], :, :width].double().T @ action[p].double())
    assert float((ws.double() - ref_ws).norm() / ref_ws.norm()) < tol


@pytest.mark.parametrize("precision", ["ieee", "tf32x3"])
def test_gamma_and_chart_grad(precision):
    chart, right, y, rows, _, _, width = _chunk(seed=1)
    flat = rows.flatten().contiguous()
    gamma = ao.pair_gamma(chart, right, y, flat, width, precision)
    ref = _gamma_ref(chart, right, y, rows, width)
    tol = 2e-5 if precision == "ieee" else 1e-4
    assert float((gamma.double() - ref).norm() / ref.norm()) < tol
    g = torch.randn_like(gamma)
    grad = torch.zeros_like(chart)
    ao.pair_chart_grad(g, y, flat, right, grad, width, precision)
    ref_grad = torch.zeros_like(chart, dtype=torch.float64)
    for p in range(len(right)):
        ref_grad[right[p], :, :width] += g[p].double() @ y.double()[rows[p]].T
    assert float((grad.double() - ref_grad).norm() / ref_grad.norm()) < tol
    assert float(grad[:, :, width:].abs().max()) == 0.0


def test_config_rejects_small_tiles(monkeypatch):
    monkeypatch.setenv("MLES_K_AO_CONFIG", "64x64x8x4x4")
    with pytest.raises(ValueError):
        ao._config("gamma")
    monkeypatch.setenv("MLES_K_AO_CONFIG", "64,32,16,4,3")
    assert ao._config("update") == (64, 32, 16, 4, 3)
    monkeypatch.delenv("MLES_K_AO_CONFIG")
    assert ao._config("gamma") == (64, 64, 16, 4, 4)


@pytest.mark.parametrize("precision", ["ieee", "tf32x3"])
def test_ragged_widths_bitwise(precision):
    """Per-pair column bounds (MLES_K_AO_RAGGED): with each atom's columns beyond its own count exactly zero (the
    runtime's pad AOs) and its pad rows pointing at zero trash rows, the ragged action / energy / update are the
    padded kernels' results bit for bit (the update to FP32-atomic ordering)."""
    chart, right, y, rows, coupling, scale, width = _chunk(seed=2, natm=5, l6=45, width=41, npairs=9, nrows=80)
    counts = torch.tensor([41, 17, 30, 1, 33], dtype=torch.int32, device="cuda")
    trash = y.shape[0]
    y = torch.cat([y, y.new_zeros(8, y.shape[1])])
    for a in range(chart.shape[0]):
        chart[a, :, int(counts[a]):] = 0.0
    rows = rows.clone()
    for p in range(len(right)):
        rows[p, int(counts[right[p]]):] = trash + torch.arange(width - int(counts[right[p]]), device="cuda") % 8
    flat = rows.flatten().contiguous()
    kchart = ao.padded_chart(chart)
    e0 = torch.zeros(len(right), dtype=torch.float64, device="cuda")
    e1 = torch.zeros_like(e0)
    a0 = ao.pair_action(kchart, right, y, flat, coupling, scale, width, precision, energy=e0)
    a1 = ao.pair_action(kchart, right, y, flat, coupling, scale, width, precision, energy=e1, widths=counts)
    assert torch.equal(a0, a1) and torch.equal(e0, e1)
    w0, w1 = torch.zeros_like(y), torch.zeros_like(y)
    ao.pair_update(kchart, right, a0, flat, w0, width, precision)
    ao.pair_update(kchart, right, a0, flat, w1, width, precision, widths=counts)
    # (the update's FP32 atomics accumulate the pairs sharing a row in a run-dependent order)
    assert float((w0[:trash] - w1[:trash]).norm() / w0[:trash].norm()) < 1e-6
    assert float(w0[trash:].abs().max()) == 0.0 and float(w1[trash:].abs().max()) == 0.0
