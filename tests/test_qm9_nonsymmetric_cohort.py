import json

import numpy as np
import pytest
from pyscf.symm import geom

from scripts.prepare_qm9_nonsymmetric_cohort import (
    SCHEMA, build_cohort, digest, limit_heldout_cohort, load_cohort, point_group,
)


def test_symmetry_detection_and_rotation():
    asymmetric = dict(numbers=[6, 7, 8, 9], positions_ang=[
        [0., 0., 0.], [1.1, .2, -.1], [-.3, 1.4, .3], [.2, -.5, 1.7]])
    tetrahedral = dict(numbers=[6, 1, 1, 1, 1], positions_ang=[
        [0., 0., 0.], [1., 1., 1.], [-1., -1., 1.], [-1., 1., -1.], [1., -1., -1.]])
    linear = dict(numbers=[1, 6, 6, 1], positions_ang=[
        [0., 0., -1.6], [0., 0., -.6], [0., 0., .6], [0., 0., 1.6]])
    old = geom.TOLERANCE
    for row, expected in ((asymmetric, "C1"), (tetrahedral, "Td"), (linear, "Dooh")):
        assert point_group(row, 1e-3) == expected
        q, _ = np.linalg.qr(np.random.default_rng(29).normal(size=(3, 3)))
        rotated = dict(row, positions_ang=(np.asarray(row["positions_ang"]) @ q + [1., 2., -1.]).tolist())
        assert point_group(rotated, 1e-3) == expected
    assert geom.TOLERANCE == old


def test_subset_keeps_split_and_bank_identity(tmp_path):
    asymmetric = dict(numbers=[6, 7, 8, 9], positions_ang=[
        [0., 0., 0.], [1.1, .2, -.1], [-.3, 1.4, .3], [.2, -.5, 1.7]])
    rows = [dict(asymmetric, config_id=s, molecular_identity=s, split=s)
            for s in ("train", "validation", "test")]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema="qm9-wb97xd-def2svpd-selection-v1",
                                      records=rows, split_counts={s: 1 for s in ("train", "validation", "test")})))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(dict(checked=2, failures=[dict(config_id="train", split="train",
                           numbers=asymmetric["numbers"], error="cold-frame-unresolved") ])))
    cohort = build_cohort(manifest, frame_audit=audit)
    assert cohort["selected_ids"] == dict(train=[], validation=["validation"], test=["test"])
    assert not cohort["policy"]["electronic_labels_used"]
    saved = tmp_path / "cohort.json"
    saved.write_text(json.dumps(cohort))
    assert load_cohort(saved, manifest)["split_counts"]["train"] == 0
    cohort["selected_ids"]["validation"] = ["test"]
    saved.write_text(json.dumps(cohort))
    with pytest.raises(ValueError, match="identity/split"):
        load_cohort(saved, manifest)


def test_bad_tolerance():
    with pytest.raises(ValueError, match="tolerance"):
        point_group({}, -1)


@pytest.fixture
def heldout_parent(tmp_path):
    counts = dict(train=12, validation=150, test=160)
    rows = [dict(config_id=f"{split}_{i}", split=split, molecular_identity=f"{split}_{i}",
                 numbers=[6, 7, 1]) for split, count in counts.items() for i in range(count)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema="qm9-wb97xd-def2svpd-selection-v1",
                                       records=rows, split_counts=counts)))
    cohort = dict(schema=SCHEMA, manifest_sha256=digest(manifest),
                  original_split_counts=counts, split_counts=counts,
                  policy=dict(electronic_labels_used=False, split_reassignment=False),
                  selected_ids={s: [r["config_id"] for r in rows if r["split"] == s] for s in counts},
                  records=[dict(config_id=r["config_id"], split=r["split"], included=True,
                                reasons=[]) for r in rows])
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps(cohort))
    return manifest, parent


def test_heldout_caps_are_label_blind_and_preserve_training(heldout_parent, tmp_path):
    manifest, parent = heldout_parent
    old_hash = digest(parent)
    old = load_cohort(parent, manifest)
    capped = limit_heldout_cohort(manifest, parent, validation_size=100, test_size=100)
    assert capped["split_counts"] == dict(train=12, validation=100, test=100)
    assert capped["selected_ids"]["train"] == old["selected_ids"]["train"]
    assert capped["heldout_subset"]["unused_heldout_counts"] == dict(validation=50, test=60)
    assert not capped["heldout_subset"]["electronic_labels_used"]
    assert not capped["heldout_subset"]["split_reassignment"]
    assert digest(parent) == old_hash
    for split in ("validation", "test"):
        keep = set(capped["selected_ids"][split])
        reserve = set(capped["heldout_subset"]["unused_heldout_ids"][split])
        assert not keep & reserve
        assert keep | reserve == set(old["selected_ids"][split])
    saved = tmp_path / "capped.json"
    saved.write_text(json.dumps(capped))
    assert load_cohort(saved, manifest) == capped
    assert limit_heldout_cohort(manifest, parent, validation_size=100, test_size=100) == capped
    changed = limit_heldout_cohort(manifest, parent, validation_size=100, test_size=100,
                                   selection_seed=17)
    assert changed["selected_ids"]["validation"] != capped["selected_ids"]["validation"]
    old["selected_ids"]["validation"].reverse()
    parent.write_text(json.dumps(old))
    reordered = limit_heldout_cohort(manifest, parent, validation_size=100, test_size=100)
    assert set(reordered["selected_ids"]["validation"]) == set(capped["selected_ids"]["validation"])


@pytest.mark.parametrize("size", [0, -1, 151, 1.5, True])
def test_heldout_caps_reject_invalid_sizes(heldout_parent, size):
    manifest, parent = heldout_parent
    with pytest.raises(ValueError, match="validation size"):
        limit_heldout_cohort(manifest, parent, validation_size=size, test_size=100)
