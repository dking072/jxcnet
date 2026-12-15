"""K0 force requests through one retained forward (model/hybrid/pair_ri_exchange.py): with the tables kept
for the force (MLES_PAIR_RI_RETAIN_GB, "auto" on data-centre GPUs), the second and later force requests of one
context (M1 S2 after S1) must equal the force of a fresh forward, for compiled (MLES_PAIR_RI_COMPILE=1) and eager
tables.  From 144eabff to 12 Nov the compiled tables' second backward read donated, overwritten buffers (test 0 S2
226.8 vs 24.3 meV/A on H200); see PairRIExchangeReference._backward_retained."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


def _tables():
    from scripts.data_files import data_file
    return Path(data_file(ROOT / "runs/audits/qm9_cs_20261007/pair_ri_k0_tables_etb17.pt"))


pytestmark = [pytest.mark.slow, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
              pytest.mark.skipif(not _tables().exists(), reason="M1 pair-RI K0 tables")]

# methyl salicylate (MMFF geometry, Angstrom)
ATOMS = [
    ("C", (2.9378, -1.6458, -0.3655)), ("O", (1.6166, -1.1139, -0.5046)), ("C", (1.2627, -0.2608, 0.4935)),
    ("O", (1.9709, 0.0512, 1.4380)), ("C", (-0.1193, 0.2563, 0.2908)), ("C", (-0.6058, 1.1519, 1.2591)),
    ("C", (-1.8908, 1.6899, 1.1540)), ("C", (-2.7049, 1.3393, 0.0801)), ("C", (-2.2353, 0.4521, -0.8876)),
    ("C", (-0.9514, -0.0872, -0.7851)), ("O", (-0.6002, -0.9451, -1.7920)), ("H", (3.6791, -0.8410, -0.3908)),
    ("H", (3.0219, -2.2251, 0.5592)), ("H", (3.1227, -2.3140, -1.2111)), ("H", (0.0174, 1.4370, 2.1056)),
    ("H", (-2.2540, 2.3816, 1.9104)), ("H", (-3.7056, 1.7556, -0.0055)), ("H", (-2.8709, 0.1781, -1.7263)),
    ("H", (0.3089, -1.2600, -1.6220)),
]


@pytest.mark.parametrize("compiled", ["1", "0"])
def test_repeated_force_requests_match_fresh_forwards(monkeypatch, compiled):
    from pyscf import gto
    monkeypatch.setenv("MLES_PAIR_RI_COMPILE", compiled)
    monkeypatch.setenv("MLES_PAIR_RI_RETAIN_GB", "4")
    monkeypatch.setenv("MLES_DATA_ROOTS", str(_tables().parent))
    from scripts.qm9_cs_runtime import _pair_ri_reference
    mol = gto.M(atom=ATOMS, basis="def2-svpd", verbose=0)
    engine = _pair_ri_reference(mol)
    x0 = torch.tensor(mol.atom_coords(), dtype=torch.float64, device="cuda")
    assert engine._retain_tables(engine.plan(x0), 1)
    gen = torch.Generator(device="cuda").manual_seed(5)
    cotangents = []
    for _ in range(2):
        g = torch.randn(mol.nao, mol.nao, generator=gen, device="cuda", dtype=torch.float64)
        cotangents.append(g + g.mT)

    def fresh(g):
        x = x0.clone().requires_grad_(True)
        k = engine.operator(x)
        return torch.autograd.grad(k, x, g.to(k.dtype))[0]

    x = x0.clone().requires_grad_(True)
    k = engine.operator(x)
    requests = [torch.autograd.grad(k, x, g.to(k.dtype), retain_graph=True)[0]
                for g in (cotangents[0], cotangents[1], cotangents[0])]
    references = [fresh(cotangents[0]), fresh(cotangents[1]), fresh(cotangents[0])]
    for got, ref in zip(requests, references):
        assert float((got - ref).norm() / ref.norm()) < 1e-5
