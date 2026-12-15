#!/usr/bin/env python3
"""Freeze a label-blind C1-only subset without modifying the QM9 bank/splits.

This is an explicitly restricted diversity experiment, not an all-QM9
qualification. PySCF's detector tolerance is an algorithm parameter (with
coordinates supplied in Angstrom), not a maximum Cartesian displacement.
Near-symmetry and cold-frame safety are kept distinct in the provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import __version__ as pyscf_version
from pyscf import symm
from pyscf.data.elements import ELEMENTS
from pyscf.symm import geom


SCHEMA = "qm9-nonsymmetric-cohort-v1"
SPLITS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def point_group(row, tolerance):
    """Coordinates/atomic numbers only; do not inspect electronic labels."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("symmetry tolerance must be positive and finite")
    z = np.asarray(row["numbers"], dtype=int)
    r = np.asarray(row["positions_ang"], dtype=float)
    if r.shape != (len(z), 3) or not np.isfinite(r).all():
        raise ValueError("invalid molecular geometry")
    old = geom.TOLERANCE
    try:
        geom.TOLERANCE = float(tolerance)
        return symm.detect_symm([(ELEMENTS[int(a)], x) for a, x in zip(z, r)], verbose=0)[0]
    finally:
        geom.TOLERANCE = old


def build_cohort(manifest, *, tolerances=(1e-4, 1e-3), frame_audit=None):
    manifest = Path(manifest)
    source = json.loads(manifest.read_text())
    if source.get("schema") != "qm9-wb97xd-def2svpd-selection-v1":
        raise ValueError("unexpected source manifest")
    rows = source["records"]
    if len({r["config_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate source IDs")
    if len({r["molecular_identity"] for r in rows}) != len(rows):
        raise ValueError("duplicate source molecular identities")
    if dict(Counter(r["split"] for r in rows)) != source["split_counts"]:
        raise ValueError("source split counts do not close")
    if not tolerances:
        raise ValueError("at least one symmetry tolerance is required")
    failures = {}
    if frame_audit is not None:
        audit = json.loads(Path(frame_audit).read_text())
        if audit["checked"] != sum(source["split_counts"][s] for s in ("train", "validation")):
            raise ValueError("frame audit does not cover the complete development roster")
        by_id = {r["config_id"]: r for r in rows}
        for failure in audit["failures"]:
            row = by_id[failure["config_id"]]
            if row["split"] != failure["split"] or row["split"] == "test":
                raise ValueError("invalid frame-audit identity/split")
            if row["numbers"] != failure["numbers"]:
                raise ValueError("frame audit atom inventory differs")
            failures[row["config_id"]] = failure["error"]
    selected = {s: [] for s in SPLITS}
    records = []
    for row in rows:
        groups = [point_group(row, t) for t in tolerances]
        reasons = []
        if any(g != "C1" for g in groups):
            reasons.append("non-C1-at-declared-tolerance")
        if row["config_id"] in failures:
            reasons.append("cold-frame-unresolved")
        if not reasons:
            selected[row["split"]].append(row["config_id"])
        records.append(dict(config_id=row["config_id"], split=row["split"],
                            point_groups=groups, included=not reasons, reasons=reasons,
                            frame_error=failures.get(row["config_id"])))
    return dict(
        schema=SCHEMA, manifest=str(manifest), manifest_sha256=digest(manifest),
        scope="restricted C1 chemical-diversity experiment; not all-QM9 qualification",
        policy=dict(allowed_groups=["C1"], detector="pyscf.symm.detect_symm",
                    pyscf_version=pyscf_version, coordinate_unit="Angstrom",
                    detector_tolerances=list(tolerances),
                    require_C1_at_every_tolerance=True, electronic_labels_used=False,
                    split_reassignment=False, runtime_frame_guard="fail closed, never silently skip",
                    test_electronic_labels_used=False,
                    frame_audit=None if frame_audit is None else str(frame_audit),
                    frame_audit_sha256=None if frame_audit is None else digest(frame_audit)),
        original_split_counts=source["split_counts"],
        selected_ids=selected, split_counts={s: len(v) for s, v in selected.items()},
        excluded_counts={s: source["split_counts"][s]-len(selected[s]) for s in SPLITS},
        element_molecule_counts={s: {str(z): sum(z in r["numbers"] for r in rows
                                  if r["config_id"] in set(selected[s]))
                                  for z in (1, 6, 7, 8, 9)} for s in SPLITS},
        records=records,
    )


def load_cohort(path, manifest):
    """Consumers still load teachers against the ORIGINAL verified manifest."""
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != SCHEMA or payload["manifest_sha256"] != digest(manifest):
        raise ValueError("cohort/manifest identity mismatch")
    original = json.loads(Path(manifest).read_text())
    by_id = {r["config_id"]: r for r in original["records"]}
    seen = set()
    for split in SPLITS:
        names = payload["selected_ids"][split]
        if len(names) != payload["split_counts"][split]:
            raise ValueError("cohort count mismatch")
        for name in names:
            if name in seen or name not in by_id or by_id[name]["split"] != split:
                raise ValueError("cohort changes source identity/split")
            seen.add(name)
    included = {r["config_id"] for r in payload["records"] if r["included"]}
    if included != seen:
        raise ValueError("cohort records and selected IDs differ")
    return payload


def limit_heldout_cohort(manifest, parent_cohort, *, validation_size, test_size,
                        selection_seed=20260927):
    """Freeze label-blind held-out subsets; never change the training roster.

    Hash ranking avoids dependence on source ordering or a library RNG version.
    Unselected eligible molecules remain held out, not reassigned or deleted.
    """
    payload = load_cohort(parent_cohort, manifest)
    eligible_counts = dict(payload["split_counts"])
    reserve = {}
    for split, size in (("validation", validation_size), ("test", test_size)):
        names = payload["selected_ids"][split]
        if type(size) is not int or not 1 <= size <= len(names):
            raise ValueError(f"{split} size must be between 1 and {len(names)}")
        def rank(name):
            key = f"{selection_seed}:{split}:{name}".encode("utf-8")
            return hashlib.sha256(key).digest(), name
        keep = set(sorted(names, key=rank)[:size])
        reserve[split] = [name for name in names if name not in keep]
        payload["selected_ids"][split] = [name for name in names if name in keep]
    selected = {s: set(payload["selected_ids"][s]) for s in SPLITS}
    for row in payload["records"]:
        if row["included"] and row["config_id"] not in selected[row["split"]]:
            row["included"] = False
            row["reasons"].append("heldout-size-cap")
    payload["split_counts"] = {s: len(v) for s, v in selected.items()}
    payload["excluded_counts"] = {
        s: payload["original_split_counts"][s] - len(selected[s]) for s in SPLITS}
    rows = json.loads(Path(manifest).read_text())["records"]
    payload["element_molecule_counts"] = {
        s: {str(z): sum(z in r["numbers"] for r in rows if r["config_id"] in selected[s])
            for z in (1, 6, 7, 8, 9)} for s in SPLITS}
    payload["heldout_subset"] = dict(
        parent_cohort=str(parent_cohort), parent_cohort_sha256=digest(parent_cohort),
        eligible_split_counts=eligible_counts, selection_seed=selection_seed,
        selection_method="lowest SHA256(UTF8(seed:split:config_id)); retain parent order",
        electronic_labels_used=False, training_unchanged=True, split_reassignment=False,
        unused_heldout_ids=reserve, unused_heldout_counts={s: len(v) for s, v in reserve.items()})
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(
        "data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json"))
    parser.add_argument("--frame-audit", type=Path)
    parser.add_argument("--tolerances", nargs="+", type=float, default=[1e-4, 1e-3])
    parser.add_argument("--parent-cohort", type=Path,
                        help="Reuse an existing frozen cohort, subsampling only held-out splits")
    parser.add_argument("--validation-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--selection-seed", type=int, default=20260927)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to replace a frozen cohort")
    if args.parent_cohort is not None:
        if args.validation_size is None or args.test_size is None or args.frame_audit is not None:
            parser.error("--parent-cohort requires both held-out sizes and no new --frame-audit")
        report = limit_heldout_cohort(
            args.manifest, args.parent_cohort, validation_size=args.validation_size,
            test_size=args.test_size, selection_seed=args.selection_seed)
    else:
        if args.validation_size is not None or args.test_size is not None:
            parser.error("held-out sizes require --parent-cohort")
        report = build_cohort(args.manifest, tolerances=args.tolerances, frame_audit=args.frame_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    load_cohort(args.output, args.manifest)
    print(json.dumps({k: report[k] for k in ("split_counts", "excluded_counts", "element_molecule_counts")}), flush=True)


if __name__ == "__main__":
    main()
