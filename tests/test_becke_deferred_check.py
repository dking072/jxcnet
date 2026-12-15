"""FP32 neighbour-Becke backward with the overflow check deferred to one host read (MLES_BECKE_DEFERRED_CHECK): the
same gradients as the per-group check, and a group whose FP32 adjoint is not finite sends every group to FP64."""
import os

import numpy as np
import torch

os.environ.setdefault("MLES_BECKE_COMPILE", "0")


def _cluster(dtype):
    rng = np.random.default_rng(5)
    natm = 40
    positions = torch.as_tensor(rng.uniform(0.0, 12.0, (natm, 3)), dtype=torch.float32).to(dtype)
    numbers = [6 if i % 2 == 0 else 1 for i in range(natm)]
    parent = torch.as_tensor(rng.integers(0, natm, 1500))
    points = (positions[parent] + torch.as_tensor(rng.normal(0.0, 1.0, (1500, 3)), dtype=dtype)).float().to(dtype)
    return positions, numbers, parent, points


def _grads(dtype, work=4096):
    from scripts import qm9_b97_tiled as tb
    positions, numbers, parent, points = _cluster(dtype)
    x = points.clone().requires_grad_(True)
    r = positions.clone().requires_grad_(True)
    w = tb.neighbour_becke(x, r, parent, cutoff_bohr=30.0, taper_bohr=3.0, rows_per_point=6, numbers=numbers,
                           work_entries=work)
    bar = torch.randn(len(w), generator=torch.Generator().manual_seed(0), dtype=torch.float32).to(dtype)
    return torch.autograd.grad((w * bar).sum(), (x, r))


def test_deferred_check_matches_per_group(monkeypatch):
    monkeypatch.setenv("MLES_BECKE_DEFERRED_CHECK", "0")
    gx0, gr0 = _grads(torch.float32)
    monkeypatch.setenv("MLES_BECKE_DEFERRED_CHECK", "1")
    gx1, gr1 = _grads(torch.float32)
    assert torch.equal(gx0, gx1) and torch.equal(gr0, gr1)


def test_deferred_fallback_runs_every_group_in_fp64(monkeypatch):
    from scripts import qm9_b97_tiled as tb
    monkeypatch.setenv("MLES_BECKE_DEFERRED_CHECK", "1")
    reference = tb._becke_kernel

    def poisoned(name):
        function = reference(name)
        if name != "backward":
            return function

        def run(bar, points, *args):
            out = function(bar, points, *args)
            return out if out.dtype == torch.float64 else torch.full_like(out, float("nan"))
        return run
    monkeypatch.setattr(tb, "_becke_kernel", poisoned)
    gx, gr = _grads(torch.float32)
    monkeypatch.setattr(tb, "_becke_kernel", reference)
    gx64, gr64 = _grads(torch.float64)
    assert torch.isfinite(gx).all() and torch.isfinite(gr).all()
    assert torch.allclose(gx.double(), gx64, rtol=1e-4, atol=1e-6)
    assert torch.allclose(gr.double(), gr64, rtol=1e-4, atol=1e-6)
