"""The molecular runtime's Gaussian S / T kernel (scripts/qm9_local_one_electron.OverlapKineticClass, McMurchie-Davidson)
against the periodic runtime's Obara-Saika tables (scripts/periodic_one_electron._OverlapClass) it replaces in M2:
S, T and their bra-centre derivatives agree to FP64 rounding for every angular class up to f."""
import itertools

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_overlap_kinetic_classes_agree(device):
    from scripts.periodic_one_electron import _OverlapClass
    from scripts.qm9_local_one_electron import OverlapKineticClass
    g = torch.Generator().manual_seed(0)
    n = 257
    a = (0.05 + 20.0 * torch.rand(n, generator=g, dtype=torch.float64)).to(device)
    b = (0.05 + 20.0 * torch.rand(n, generator=g, dtype=torch.float64)).to(device)
    x = (3.0 * torch.randn(n, 3, generator=g, dtype=torch.float64)).to(device)
    for la, lb in itertools.product(range(4), repeat=2):
        ref = _OverlapClass(la, lb, device)
        new = OverlapKineticClass(la, lb, device)
        s0, t0 = ref.terms(a, b, x, derivative=False)
        s1, t1 = new.terms(a, b, x, derivative=False)
        _, _, ds0, dt0 = ref.terms(a, b, x, derivative=True)
        s2, t2, ds1, dt1 = new.terms(a, b, x, derivative=True)
        for u, v in ((s0, s1), (t0, t1), (s0, s2), (t0, t2), (ds0, ds1), (dt0, dt1)):
            scale = float(u.abs().max()) + 1e-300
            assert float((u - v).abs().max()) <= 1e-12 * scale, (la, lb)
        assert torch.equal(ref.kron, new.kron)
