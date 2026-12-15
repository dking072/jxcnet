#!/usr/bin/env python3
"""QUEST (https://github.com/pfloos/QUESTDB) singlet excitations of closed-shell H/C/N/O/F molecules: geometries,
theoretical best estimates (TBE/aug-cc-pVTZ), state labels and the database's TD-DFT values (wB97X-D, PBE0, ...).

Usage: build_quest_manifest.py <QUESTDB checkout> <output.json> [spin multiplicity: 1 (default) or 3].  The checkout
is read as data only; spin 3 gives the triplet manifest (same molecules / geometries, triplet TBEs)."""
import collections
import glob
import json
import os
import sys

Z = dict(H=1, C=6, N=7, O=8, F=9)
IONS = {"phenolate": -1, "pyridinium": 1}
ALIASES = {"carbon dioxyde": "carbon_dioxide", "aza-naphthalene": "azanaphthalene", "napthoquinone": "naphthoquinone",
           "criegee interm.": "criegee_intermediate", "nitrodimethylaniline": "nitrodimethylaniniline",
           "bimane (syn)": "bimane_syn", "bimane (anti)": "bimane_anti", "indacene (d2h)": "indacene_2",
           "indacene (c2h)": "indacene_1", "pentalene (d2h)": "pentalene_2", "phenyl-pyrrole (twisted)": "phenyl-pyrrole_2",
           "dimethylaminobenzonitrile (twisted)": "dimethylaminobenzonitrile_2"}
TDDFT = ("wB97X-D", "PBE0", "B3LYP", "CAM-B3LYP", "tCAM-B3LYP", "M06-2X", "wB97X", "LC-wPBE")


def main():
    root, output = sys.argv[1], sys.argv[2]
    spin = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    files = {os.path.basename(p)[:-4].lower(): p for p in glob.glob(os.path.join(root, "geometries/xyz", "*.xyz"))}

    def geometry(name):
        key = name.strip().lower()
        key = ALIASES.get(key, key.replace(" ", "_"))
        return files.get(key) or files.get(key + "_1")

    rows, skipped = collections.defaultdict(list), collections.Counter()
    for subset in ("MAIN", "BIO", "CHROM"):
        for f in sorted(glob.glob(os.path.join(root, "data/json", subset, "*.json"))):
            for e in json.load(open(f)):
                if e.get("Spin") != spin or e.get("TBE/AVTZ") is None:
                    continue
                path = geometry(e["Molecule"])
                if path is None:
                    skipped["no geometry"] += 1
                    continue
                lines = open(path).read().splitlines()
                atoms = [line.split() for line in lines[2:2 + int(lines[0])]]
                if any(a[0] not in Z for a in atoms):
                    skipped["elements"] += 1
                    continue
                key = os.path.basename(path)[:-4]
                charge = IONS.get(key.split("_")[0].lower(), 0)
                if "Charge:" in lines[1]:
                    charge = int(lines[1].split("Charge:")[1].split()[0])
                if charge != 0 or sum(Z[a[0]] for a in atoms) % 2:
                    skipped["charged or open shell"] += 1
                    continue
                rows[key].append(dict(subset=subset, state=e["State"], nature=e.get("V/R"), type=e.get("Type"),
                                      safe=e.get("Safe ? (~50 meV)"), special=e.get("Special ?"),
                                      t1=e.get("%T1 [CC3/AVTZ]"), f=e.get("f [LR-CC3/AVTZ]"), tbe=e["TBE/AVTZ"],
                                      tddft={k: e[k] for k in TDDFT if e.get(k) is not None}))
    manifest = []
    for key, states in sorted(rows.items()):
        lines = open(files[key.lower()]).read().splitlines()
        atoms = [line.split() for line in lines[2:2 + int(lines[0])]]
        manifest.append(dict(id=key, numbers=[Z[a[0]] for a in atoms], positions_ang=[[float(v) for v in a[1:4]] for a in atoms],
                             states=sorted(states, key=lambda s: s["tbe"])))
    json.dump(manifest, open(output, "w"), indent=1)
    states = [s for m in manifest for s in m["states"]]
    print(len(manifest), "molecules,", len(states), {1: "singlets", 3: "triplets"}.get(spin, spin), "; valence", sum(s["nature"] == "V" for s in states),
          "safe", sum(s["safe"] == "Y" for s in states), "with wB97X-D", sum("wB97X-D" in s["tddft"] for s in states),
          "skipped", dict(skipped))


if __name__ == "__main__":
    main()
