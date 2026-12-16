"""scripts/periodic_k0_fused.py (PeriodicPairRIK0 ``fused``): the pair-block K0 contraction and its adjoint against the
per-centre batch contraction (batch metrics from the pair pool) on a small triclinic two-water cell, whose
neighbourhoods hold several images of one atom; and the fused plan through the helper's pack / unpack."""
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
# the training layout, else the model file of checkpoints.json (m2_k0_tables) in CKPT_DIR
TABLES = Path(__file__).resolve().parents[1] / "runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"
if not TABLES.exists() and os.environ.get("CKPT_DIR"):
    TABLES = Path(os.environ["CKPT_DIR"]).expanduser() / "m2_k0_tables.pt"
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
              pytest.mark.skipif(not TABLES.exists(), reason="K0 tables")]

BOHR = 0.529177210903
LATTICE = np.array([[4.6, 0.0, 0.0], [1.2, 4.5, 0.0], [-0.8, 0.9, 4.9]]) / BOHR
ATOMS = np.array([[0.1, 0.2, 0.3], [0.9, 0.1, 0.4], [-0.2, 0.9, 0.1],
                  [2.6, 2.1, 1.9], [3.3, 2.5, 1.4], [2.2, 2.9, 2.5]]) / BOHR
NUMBERS = [8, 1, 1, 8, 1, 1]


def _engine(**kw):
    from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
    return PeriodicPairRIK0(str(TABLES), NUMBERS, fit_cutoff=10.0, dtype=torch.float32, gemm_dtype=torch.float32,
                            batch_metric=True, **kw)


def _k_and_force(k0, cotangent):
    lat = torch.as_tensor(LATTICE, device="cuda")
    r = torch.as_tensor(ATOMS, device="cuda").requires_grad_(True)
    k = k0.operator(r, lat).double()
    return k.detach(), torch.autograd.grad(k, r, cotangent)[0]


def test_fused_k0_matches_batch_contraction():
    batch, fused = _engine(), _engine(fused=True)
    n = batch.n_ao
    g = torch.randn(n, n, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda", dtype=torch.float64)
    g = 0.5 * (g + g.mT)
    kb, fb = _k_and_force(batch, g)
    kf, ff = _k_and_force(fused, g)
    assert torch.equal(kf, kf.mT)                                   # placed with its transpose: exactly symmetric
    assert float((kf - kb).abs().max()) < 2e-6 * float(kb.abs().max())
    assert float((ff - fb).norm()) < 1e-5 * float(fb.norm())


def test_fused_plan_through_pack_unpack():
    """The helper process's path: a CPU plan packed into one buffer, unpacked as device views."""
    from scripts.periodic_k0_planner import pack, unpack
    from scripts.periodic_pair_ri_k0 import _FoldedEngine
    from model.hybrid.pair_ri_exchange import _PairRIFunction
    k0 = _engine(fused=True)
    lat = torch.as_tensor(LATTICE, device="cuda")
    r = torch.as_tensor(ATOMS, device="cuda")
    offset, parent, image = k0.topology(r, lat)
    extended = ((r - offset)[torch.as_tensor(parent, device="cuda")]
                + torch.as_tensor(image, dtype=r.dtype, device="cuda") @ lat).float()
    fold = np.concatenate([k0.ao_offset[q] + np.arange(k0.atom_ao[q]) for q in parent])
    symbols = [k0.symbols[q] for q in parent]
    kw = dict(dtype=torch.float32, gemm_dtype=torch.float32, fit_cutoff=10.0, batch_metric=True, fused=True)
    cpu = _FoldedEngine(k0.tables, symbols, len(NUMBERS), fold, k0.n_ao, device="cpu", **kw)
    structure, buffer = pack(cpu.plan(extended.cpu().double(), n_channels=1))
    plan = unpack(structure, torch.from_numpy(buffer).cuda())
    assert plan.supers[0]._fused["ptab"].is_cuda and plan.supers[0]._fused_groups
    outs = []
    for prefetched in (None, plan):
        eng = _FoldedEngine(k0.tables, symbols, len(NUMBERS), fold, k0.n_ao, device="cuda", **kw)
        if prefetched is not None:
            eng._prefetched = (prefetched, {})
        outs.append(_PairRIFunction.apply(extended, eng, ((1.0, 0.0),))[0])
    assert float((outs[0] - outs[1]).abs().max()) < 1e-6 * float(outs[0].abs().max())


def test_fused_tables_match_eager_tables():
    """scripts/periodic_k0_tables.py: the fit / metric tables and their position gradient (through the Wigner rows
    and distances) against the eager chunked evaluation, on the same plan."""
    from scripts import periodic_k0_tables
    from scripts.periodic_pair_ri_k0 import _FoldedEngine
    k0 = _engine(fused=True)
    lat = torch.as_tensor(LATTICE, device="cuda")
    r = torch.as_tensor(ATOMS, device="cuda")
    offset, parent, image = k0.topology(r, lat)
    extended = ((r - offset)[torch.as_tensor(parent, device="cuda")]
                + torch.as_tensor(image, dtype=r.dtype, device="cuda") @ lat).float()
    fold = np.concatenate([k0.ao_offset[q] + np.arange(k0.atom_ao[q]) for q in parent])
    eng = _FoldedEngine(k0.tables, [k0.symbols[q] for q in parent], len(NUMBERS), fold, k0.n_ao, device="cuda",
                        dtype=torch.float32, gemm_dtype=torch.float32, fit_cutoff=10.0, batch_metric=True, fused=True)
    plan = eng.plan(extended, n_channels=1)
    sup = plan.supers[0]
    weights = torch.as_tensor(((1.0, 0.0),), dtype=torch.float32, device="cuda").T
    gen = torch.Generator(device="cuda").manual_seed(5)
    outs = []
    for fused in (False, True):
        leaf = extended.detach().requires_grad_(True)
        wigner = eng._wigner(leaf, plan)
        if fused:
            r_all, wall = periodic_k0_tables.pair_inputs(eng, leaf, plan, wigner)
            fits, pool = periodic_k0_tables.tables(eng, sup, r_all, wall, weights)
        else:
            fits, pool = eng._tables(leaf, plan, sup, weights, wigner)
        values = list(fits.values()) + list(pool.values())
        gen.manual_seed(5)
        cot = [torch.randn(v.shape, generator=gen, device="cuda") for v in values]
        grad = torch.autograd.grad(values, leaf, cot)[0]
        outs.append(([v.detach() for v in values], grad))
    for a, b in zip(outs[0][0], outs[1][0]):
        assert float((a - b).abs().max()) < 2e-6 * max(1.0, float(a.abs().max()))
    ga, gb = outs[0][1], outs[1][1]
    assert float((ga - gb).norm()) < 1e-5 * float(ga.norm())
