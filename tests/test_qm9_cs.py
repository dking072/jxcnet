"""CPU contracts for the cold component-separated QM9 path (no GPU, no bank data)."""
import os

os.environ.setdefault("FOCK_INFERENCE_DISABLE_GPU4PYSCF", "1")

import numpy as np
import pytest


def _water(positions=None):
    from pyscf import gto
    xyz = positions if positions is not None else np.array(
        [[0., 0., 0.117], [0., 0.757, -0.469], [0., -0.757, -0.469]])
    return gto.M(atom=[(8, tuple(xyz[0])), (1, tuple(xyz[1])), (1, tuple(xyz[2]))],
                 unit="Angstrom", basis="def2-svpd", verbose=0), xyz


def test_rotate_record_transforms_every_ao_quantity_covariantly():
    from scipy.spatial.transform import Rotation
    from scripts.train_qm9_cs import rotate_record
    mol, xyz = _water()
    rng = np.random.default_rng(3)
    a = rng.normal(size=(mol.nao, mol.nao)); p = a @ a.T / mol.nao
    v = rng.normal(size=(mol.nao, mol.nao)); v = v + v.T
    c = rng.normal(size=(mol.nao, mol.nao))
    force = rng.normal(size=(3, 3))
    record = dict(
        teacher=dict(numbers=np.array([8, 1, 1]), positions_ang=xyz, overlap=mol.intor("int1e_ovlp"),
                     p_alpha=p / 2, p_beta=p / 2, mo_coeff=c),
        p0=p, ip=None, owner=None, target=dict(b97=(v, force)),
        row=dict(numbers=[8, 1, 1], positions_ang=xyz.tolist()))
    q = Rotation.random(random_state=5).as_matrix()
    out = rotate_record(record, q)
    rotated, _ = _water(xyz @ q.T)
    u = mol.ao_rotation_matrix(q)
    # Invariants of a rigid rotation: traces of products and force norms.
    assert np.allclose(out["teacher"]["overlap"], rotated.intor("int1e_ovlp"), atol=1e-10)
    assert np.isclose(np.trace(out["teacher"]["p_alpha"] @ out["teacher"]["overlap"]),
                      np.trace(p / 2 @ mol.intor("int1e_ovlp")))
    assert np.isclose(np.vdot(out["target"]["b97"][0], out["p0"]), np.vdot(v, p))
    assert np.allclose(out["target"]["b97"][1], force @ q.T)
    assert np.allclose(out["teacher"]["mo_coeff"], u.T @ c)
    assert np.allclose(out["ip"], rotated.intor("int1e_ipovlp", comp=3))


def test_semilocal_reference_linear_gradient_matches_geometry_derivative():
    """The epsilon-derivative of the fixed-density gradient is the fixed-P force of P:V[P0]."""
    from pyscf.data.nist import BOHR
    from scripts.generate_qm9_sl0_reference_bank import SemilocalQuadrature, teacher_grids
    mol, xyz = _water()
    rng = np.random.default_rng(11)
    ao = rng.normal(size=(mol.nao, 5)) * 0.2
    p0 = ao @ ao.T
    delta = 0.05 * (lambda b: b + b.T)(rng.normal(size=(mol.nao, mol.nao)))
    quad = SemilocalQuadrature(mol, teacher_grids(mol), 2000)
    eps = 1e-3
    analytic = (quad.gradient(p0 + eps * delta) - quad.gradient(p0 - eps * delta)) / (2 * eps)

    def linear_energy(shift):
        moved = xyz.copy(); moved[0, 2] += shift * BOHR
        m, _ = _water(moved)
        q = SemilocalQuadrature(m, teacher_grids(m), 2000)
        return float(np.vdot(delta, q.energy_operator(p0)[1]))

    h = 1e-3
    fd = (-linear_energy(2 * h) + 8 * linear_energy(h) - 8 * linear_energy(-h) + linear_energy(-2 * h)) / (12 * h)
    assert abs(fd - analytic[0, 2]) < 1e-6


def test_lebedev_chart_source_rejects_wrong_angular_order():
    import torch
    from scripts.qm9_cs_boundary import LebedevChartSource, b97_rule
    source = LebedevChartSource(torch.device("cpu"), b97_rule(110), 50)
    row = dict(numbers=[8, 1, 1], positions_ang=_water()[1].tolist())
    with pytest.raises(ValueError, match="incomplete angular design"):
        source.prepare(row)
