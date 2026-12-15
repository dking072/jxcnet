from pathlib import Path

import numpy as np
import pytest

from scripts.qm9_transfer_dataset import (
    QM9J0ReferenceBank, QM9K0ReferenceBank, QM9TeacherBank,
    require_completed_bank,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json"
PILOT = ROOT / "runs/audits/qm9_wb97xd_3000_20260925/pilot"
EARLY = ROOT / "runs/audits/qm9_wb97xd_3000_20260925/early_bank"
K0_PILOT = ROOT / "runs/audits/qm9_wb97xd_3000_20260925/k0_reference_pilot"
J0_PILOT = ROOT / "runs/audits/qm9_wb97xd_3000_20260925/j0_reference_pilot"


@pytest.mark.skipif(not PILOT.is_dir(), reason="pilot copy is not present")
def test_pilot_variable_size_and_component_closure():
    bank = QM9TeacherBank(MANIFEST, PILOT)
    samples = [bank.load(config_id) for split in ("train", "validation", "test")
               for config_id in bank.available(split)]
    assert len(samples) == 4
    assert len({sample.metadata["molecular_identity"] for sample in samples}) == 4
    assert len({sample.arrays["overlap"].shape[0] for sample in samples}) > 1
    for sample in samples:
        j, b97, k, xck = (sample.target(name) for name in ("j", "b97", "k", "xck"))
        for block in ("oo", "ov", "low_vv"):
            np.testing.assert_allclose(b97[block] + k[block], xck[block], atol=2e-8)
        np.testing.assert_allclose(
            b97["force_fixed_p_ha_per_bohr"] + k["force_fixed_p_ha_per_bohr"],
            xck["force_fixed_p_ha_per_bohr"], atol=2e-7,
        )
        assert j["operator_ao"].shape == sample.arrays["overlap"].shape


def test_manifest_splits_are_molecule_disjoint():
    bank = QM9TeacherBank(MANIFEST, ROOT / "data/does-not-exist", verify_hashes=False)
    assert [len(bank.rows[split]) for split in ("train", "validation", "test")] == [2400, 300, 300]
    assert len({row["molecular_identity"] for rows in bank.rows.values() for row in rows}) == 3000


def test_partial_mirror_cannot_be_used_as_complete_training_bank(tmp_path):
    bank = QM9TeacherBank(MANIFEST, tmp_path)
    with pytest.raises(FileNotFoundError):
        require_completed_bank(bank)


@pytest.mark.skipif(not (K0_PILOT / "records/qm9_000003.meta.json").is_file(),
                    reason="exact neutral-reference pilot is not present")
def test_k0_supplement_closes_to_full_exchange():
    source = QM9TeacherBank(MANIFEST, EARLY)
    k0 = QM9K0ReferenceBank(source, K0_PILOT)
    for name in ("qm9_000002", "qm9_000003", "qm9_000184"):
        sample = k0.load(name)
        full = sample.source.target("k")
        reference = sample.target("k0")
        deformation = sample.target("delta_k")
        for block in ("operator_ao", "oo", "ov", "low_vv",
                      "force_fixed_p_ha_per_bohr"):
            np.testing.assert_allclose(reference[block] + deformation[block],
                                       full[block], atol=2e-8)
        assert abs(sample.metadata["fixed_p_fd_error_ha_per_bohr"]) < 2e-6


@pytest.mark.skipif(not (J0_PILOT / "records/qm9_000003.meta.json").is_file(),
                    reason="exact neutral-reference J pilot is not present")
def test_j0_supplement_closes_to_full_hartree():
    source = QM9TeacherBank(MANIFEST, EARLY)
    j0 = QM9J0ReferenceBank(source, J0_PILOT)
    for name in ("qm9_000002", "qm9_000003", "qm9_000184", "qm9_132590"):
        sample = j0.load(name)
        full = sample.source.target("j")
        reference = sample.target("j0")
        deformation = sample.target("delta_j")
        for block in ("operator_ao", "oo", "ov", "low_vv",
                      "force_fixed_p_ha_per_bohr"):
            np.testing.assert_allclose(reference[block] + deformation[block],
                                       full[block], atol=2e-8)
        assert abs(sample.metadata["fixed_p_fd_error_ha_per_bohr"]) < 2e-6
