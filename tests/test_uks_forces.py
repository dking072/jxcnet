"""Analytic UKS forces of the open-shell runtime (scripts/qm9_cs_open_shell.uks_forces).

Closed-shell limit: at P_alpha = P_beta = P/2 the UKS energy is the closed-shell energy, so uks_forces must equal
the closed-shell runtime forces (qm9_cs_runtime.forces) at the same density; an open-shell doublet's force has no
net translation.  Needs CUDA and the M1 checkpoint (CKPT_DIR, test-suite/common/env.sh); slow.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

CKPT = Path(os.environ.get("CKPT_DIR", "checkpoints")).expanduser() / "m1_joint_6k.pt"
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not torch.cuda.is_available() or not CKPT.exists(), reason="CUDA and the checkpoint of the organic model")]

WATER = ([8, 1, 1], [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7552, -0.4652]])
MEV_ANG_PER_HA_BOHR = 27211.386245988 / 0.529177210903


@pytest.fixture(scope="module")
def runtime():
    from scripts.dscf_forces import _runtime
    return _runtime(str(CKPT))


def _engine(runtime, charge, unpaired):
    from scripts.dscf_forces import Engine
    model, _, options, kw = runtime
    return Engine(model, options, kw, *WATER, charge, unpaired, tolerance=1e-6, energy_tolerance=1e-8,
                  iterations=200)


def test_closed_shell_limit(runtime):
    from scripts.dscf_forces import closed_shell_limit
    engine = _engine(runtime, 0, 0)
    check = closed_shell_limit(engine, engine.context())
    assert check["closed_uks_same_density_max_mev_ang"] < 0.1, check
    assert check["closed_uks_scf_rms_mev_ang"] < 1.0, check


def test_open_shell_net_force(runtime):
    from scripts.qm9_cs_open_shell import uks_forces
    engine = _engine(runtime, 1, 1)
    ctx = engine.context()
    nel = ctx.mol.nelectron
    ref = engine.solve(ctx, (nel + 1) // 2, (nel - 1) // 2, None)
    assert ref["converged"] and abs(ref["s2"] - 0.75) < 0.05
    total, dispersion = uks_forces(ctx, ref["state"])
    net = (total - dispersion).sum(0).double().cpu().numpy() * MEV_ANG_PER_HA_BOHR
    assert np.abs(net).max() < 0.5, net
