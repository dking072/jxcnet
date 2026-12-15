"""Freeze a diverse molecule-disjoint QM9 geometry roster, without reusing labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import tarfile

import numpy as np

ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
PUBLISHED_ARCHIVE_MD5 = "ad1ebd51ee7f5b3a6e32e974e5d54012"


def digest(path, kind="sha256"):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def parse_xyz(text):
    lines = text.splitlines()
    n = int(lines[0])
    index = int(lines[1].split()[1])
    atoms = [line.split() for line in lines[2:n + 2]]
    numbers = [ELEMENTS[a[0]] for a in atoms]
    positions = [[float(x.replace("*^", "e")) for x in a[1:4]] for a in atoms]
    smiles = lines[n + 3].split()[-1]
    inchi = lines[n + 4].split()[-1]
    xyz = np.asarray(positions)
    if len(atoms) != n or xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("invalid geometry")
    if sum(numbers) % 2 or "." in smiles or not inchi.startswith("InChI="):
        raise ValueError("not a connected closed-shell QM9 parent")
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    if distances.min() < .5:
        raise ValueError("severe atomic overlap")
    return dict(config_id=f"qm9_{index:06d}", source_index=index,
                numbers=numbers, positions_ang=positions, smiles=smiles,
                molecular_identity=inchi, charge=0, spin=0,
                n_heavy=sum(z != 1 for z in numbers))


def select_diverse(candidates, count, seed):
    """Sqrt-population stratification prevents rare chemistry being swamped."""
    buckets = defaultdict(list)
    for row in sorted(candidates, key=lambda r: r["config_id"]):
        z = row["numbers"]
        key = (row["n_heavy"], 7 in z, 8 in z, 9 in z)
        buckets[key].append(row)
    rng = random.Random(seed)
    for rows in buckets.values():
        rng.shuffle(rows)
    sizes = {k: len(v) for k, v in buckets.items()}
    taken = Counter()
    if count > sum(sizes.values()):
        raise ValueError("insufficient distinct eligible molecules")
    selected = []
    for _ in range(count):
        key = min((k for k in buckets if buckets[k]),
                  key=lambda k: ((taken[k] + 1) / sizes[k]**.5, k))
        selected.append(buckets[key].pop())
        taken[key] += 1
    rng.shuffle(selected)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--uncharacterized", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20260925)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.archive, "md5") != PUBLISHED_ARCHIVE_MD5:
        raise ValueError("archive differs from published Figshare file 3195389")
    excluded = {int(fields[0]) for line in args.uncharacterized.read_text().splitlines()
                if (fields := line.split()) and fields[0].isdigit()}
    if len(excluded) != 3054:
        raise ValueError("expected the complete 3054-entry QM9 consistency exclusion list")
    candidates, identities, rejected = [], set(), Counter()
    # Stream the archive: never extract 134k files or retain their geometry arrays.
    with tarfile.open(args.archive, "r|bz2") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".xyz"):
                continue
            try:
                row = parse_xyz(archive.extractfile(member).read().decode())
            except (ValueError, KeyError) as exc:
                rejected[type(exc).__name__] += 1
                continue
            if row["source_index"] in excluded:
                rejected["published_uncharacterized"] += 1
                continue
            if row["molecular_identity"] in identities:
                rejected["duplicate_relaxed_inchi"] += 1
                continue
            identities.add(row["molecular_identity"])
            row.pop("positions_ang")
            row["archive_member"] = member.name
            candidates.append(row)
    selected = select_diverse(candidates, args.count, args.seed)
    by_id = {row["config_id"]: row for row in selected}
    members = {row["archive_member"] for row in selected}
    with tarfile.open(args.archive, "r|bz2") as archive:
        for member in archive:
            if member.name in members:
                raw = archive.extractfile(member).read()
                row = parse_xyz(raw.decode())
                by_id[row["config_id"]].update(positions_ang=row["positions_ang"],
                    source_xyz_sha256=hashlib.sha256(raw).hexdigest())
    for i, row in enumerate(selected):
        row["selection_rank"] = i
        row["split"] = "train" if i < int(.8*args.count) else (
            "validation" if i < int(.9*args.count) else "test")
    manifest = dict(schema="qm9-wb97xd-def2svpd-selection-v1", seed=args.seed,
        source_url="https://doi.org/10.6084/m9.figshare.978904_D12",
        archive_sha256=digest(args.archive), exclusion_sha256=digest(args.uncharacterized),
        source_license="CC0", source_labels_used=False,
        geometry_scope="QM9 stored B3LYP equilibrium geometries, no reoptimization or rattles",
        selection="sqrt-population stratified by heavy count and N/O/F presence, unique relaxed InChI",
        split_unit="distinct relaxed molecular InChI; never split conformations",
        split_counts=dict(Counter(r["split"] for r in selected)),
        element_molecule_counts={str(z):sum(z in r["numbers"] for r in selected) for z in ELEMENTS.values()},
        heavy_atom_counts=dict(Counter(r["n_heavy"] for r in selected)),
        eligible_parents=len(candidates), rejected=dict(rejected), records=selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k:v for k,v in manifest.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
