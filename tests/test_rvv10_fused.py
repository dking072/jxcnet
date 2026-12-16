"""The fused FP64 rVV10 (scripts/periodic_rvv10_fused.py) against the line-by-line CP2K port (NumPy reference)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

# the training layout, else the model file of checkpoints.json (m2_rvv10_kernel) in CKPT_DIR
KERNEL = Path(__file__).resolve().parents[1] / "runs/pbeh40_k0/rVV10_kernel_table.dat"
if not KERNEL.exists() and os.environ.get("CKPT_DIR"):
    KERNEL = Path(os.environ["CKPT_DIR"]).expanduser() / "m2_rvv10_kernel.dat"


def _density(lattice, mesh, seed):
    """A smooth positive periodic density (Gaussians at random sites, minimum image) on the mesh of ``lattice``."""
    rng = np.random.default_rng(seed)
    f = np.stack(np.meshgrid(*[np.arange(n) / n for n in mesh], indexing="ij"), -1)
    rho = np.full(mesh, 1e-9)
    for s in rng.uniform(0.0, 1.0, (6, 3)):
        d = (f - s + 0.5) % 1.0 - 0.5
        r2 = ((d @ lattice) ** 2).sum(-1)
        rho += rng.uniform(0.05, 0.4) * np.exp(-r2 / rng.uniform(0.8, 2.5))
    return rho


@pytest.mark.skipif(not KERNEL.exists(), reason="rVV10 kernel table")
@pytest.mark.parametrize("lattice", [np.diag([9.0, 10.0, 11.0]),
                                     np.array([[9.0, 0.0, 0.0], [2.0, 9.5, 0.0], [1.0, -1.5, 10.0]])])
def test_fused_matches_reference(lattice):
    from scripts.periodic_rvv10_cp2k import load_kernel, rvv10_energy_potential
    from scripts.periodic_rvv10_fused import rvv10_energy_potential_fused
    kernel = load_kernel(KERNEL)
    mesh = (27, 25, 29)
    rho = _density(lattice, mesh, 3)
    ref = rvv10_energy_potential(rho, lattice, kernel)
    energy, v = rvv10_energy_potential_fused(torch.as_tensor(rho, device="cuda"), lattice, kernel)
    assert abs(energy - ref.energy) < 1e-12 * max(1.0, abs(ref.energy))
    v = v.cpu().numpy()
    # where the density is ~1e-9 both potentials carry the FFT roundoff of the spectral gradient amplified by
    # |grad n| / n: the density-weighted difference (what enters energies and operators) is FP64-tight (NumPy pocketfft against cuFFT here: ~1e-11)
    dv = np.abs(v - ref.potential)
    assert (dv * rho).sum() < 1e-10 * (np.abs(ref.potential) * rho).sum()      # FP32 arithmetic: ~1e-7
    assert np.sqrt(np.mean(dv ** 2)) < 1e-9 * np.abs(ref.potential).max()
    # alpha chunks (the large-cell memory bound) give the same result
    energy2, v2 = rvv10_energy_potential_fused(torch.as_tensor(rho, device="cuda"), lattice, kernel,
                                               chunk_bytes=8 * rho.size * 6)
    assert abs(energy2 - energy) < 1e-13 * max(1.0, abs(energy))
    assert np.abs(v2.cpu().numpy() - v).max() < 1e-13 * np.abs(v).max()
