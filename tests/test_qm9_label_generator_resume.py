"""Record-level restart safety, not a physical teacher-accuracy certificate.

Exercise the unchanged generators with synthetic integral results. Preemption
must not expose a partial record, and resumption must checksum existing data.
The actual physical authorities are separately checked by the pilot runs.
"""

import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest


KINDS = ("teacher", "k0", "j0")
NAME = "qm9_restart_probe"


def setup_generator(kind, tmp_path, monkeypatch):
    module_name = ("generate_qm9_wb97xd_bank" if kind == "teacher"
                   else f"generate_qm9_{kind}_reference_bank")
    module = importlib.import_module(f"scripts.{module_name}")
    row = dict(config_id=NAME, split="train", numbers=[1],
               positions_ang=[[0., 0., 0.]], molecular_identity="synthetic",
               source_xyz_sha256="synthetic-xyz")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(
        schema="qm9-wb97xd-def2svpd-selection-v1", records=[row])))
    output = tmp_path / kind
    calls = []

    def fake_teacher(numbers, positions, args):
        del numbers, positions, args
        calls.append(kind)
        return {"synthetic": np.array([1., 2.])}, {"nao": 1}

    def fake_reference(arrays, free_atoms, **kwargs):
        del arrays, free_atoms, kwargs
        calls.append(kind)
        return {"synthetic": np.array([1., 2.])}, {}

    argv = [module_name, "--manifest", str(manifest),
            "--output", str(output), "--config-ids", NAME]
    if kind == "teacher":
        monkeypatch.setattr(module, "_hybrid_record", fake_teacher)
        monkeypatch.setattr(module, "component_forces", lambda *args: ({}, {}))
    else:
        class FakeSource:
            manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()

            def __init__(self, *args, **kwargs):
                self.rows = dict(train=[row], validation=[], test=[])

            def load(self, name):
                assert name == NAME
                return SimpleNamespace(arrays={}, split="train",
                    metadata={"record_sha256": "synthetic-source"})

        free_atoms = tmp_path / "free_atoms.pt"
        free_atoms.write_bytes(b"synthetic reference identity")
        monkeypatch.setattr(module, "QM9TeacherBank", FakeSource)
        monkeypatch.setattr(module.FreeAtomReferenceBank, "load", lambda *args: object())
        name = "reference_exchange_labels" if kind == "k0" else "reference_hartree_labels"
        monkeypatch.setattr(module, name, fake_reference)
        argv += ["--bank", str(tmp_path / "source"), "--free-atoms", str(free_atoms)]
    monkeypatch.setattr("sys.argv", argv)
    return module, output, calls


def record_paths(output):
    record = output / "records" / f"{NAME}.npz"
    return record, record.with_suffix(".meta.json")


def assert_complete_record(output):
    record, metadata_path = record_paths(output)
    metadata = json.loads(metadata_path.read_text())
    assert metadata["record_sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()
    with np.load(record, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["synthetic"], [1., 2.])
    report = json.loads((output / "shard_0000.json").read_text())
    assert report["complete"] is True
    assert not report["failures"]


@pytest.mark.parametrize("kind", KINDS)
def test_resume_after_array_commit_before_metadata(kind, tmp_path, monkeypatch):
    module, output, calls = setup_generator(kind, tmp_path, monkeypatch)
    original = module._atomic_json

    def interrupt_metadata(path, payload):
        if path.name.endswith(".meta.json"):
            raise KeyboardInterrupt("simulated preemption before metadata commit")
        original(path, payload)

    monkeypatch.setattr(module, "_atomic_json", interrupt_metadata)
    with pytest.raises(KeyboardInterrupt):
        module.main()
    record, metadata = record_paths(output)
    assert record.is_file()
    assert not metadata.exists()
    assert not (output / "shard_0000.json").exists()
    monkeypatch.setattr(module, "_atomic_json", original)
    module.main()
    assert calls == [kind, kind]
    assert_complete_record(output)

    # A complete restart reuses exactly the committed record, not new integrals.
    before = (record.read_bytes(), metadata.read_bytes())
    module.main()
    assert calls == [kind, kind]
    assert before == (record.read_bytes(), metadata.read_bytes())
    assert_complete_record(output)


@pytest.mark.parametrize("kind", KINDS)
def test_resume_overwrites_only_uncommitted_temporary(kind, tmp_path, monkeypatch):
    module, output, calls = setup_generator(kind, tmp_path, monkeypatch)
    original = module._atomic_npz

    def interrupt_array(path, **arrays):
        del arrays
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(path.suffix + ".tmp").write_bytes(b"incomplete serialization")
        raise KeyboardInterrupt("simulated preemption during serialization")

    monkeypatch.setattr(module, "_atomic_npz", interrupt_array)
    with pytest.raises(KeyboardInterrupt):
        module.main()
    record, metadata = record_paths(output)
    assert not record.exists()
    assert not metadata.exists()
    assert record.with_suffix(record.suffix + ".tmp").is_file()
    monkeypatch.setattr(module, "_atomic_npz", original)
    module.main()
    assert calls == [kind, kind]
    assert not record.with_suffix(record.suffix + ".tmp").exists()
    assert_complete_record(output)


@pytest.mark.parametrize("kind", KINDS)
def test_corrupted_committed_record_fails_without_replacing_it(kind, tmp_path, monkeypatch):
    module, output, calls = setup_generator(kind, tmp_path, monkeypatch)
    module.main()
    assert_complete_record(output)
    record, metadata_path = record_paths(output)
    metadata = json.loads(metadata_path.read_text())
    metadata["record_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata))
    before = (record.read_bytes(), metadata_path.read_bytes())
    with pytest.raises(SystemExit, match="1"):
        module.main()
    assert calls == [kind]
    assert before == (record.read_bytes(), metadata_path.read_bytes())
    report = json.loads((output / "shard_0000.json").read_text())
    assert report["complete"] is False
    assert len(report["failures"]) == 1
    assert "incompatible existing" in report["failures"][0]["error"]
