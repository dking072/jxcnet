#!/usr/bin/env python3
"""GMTKN55 G21IP / G21EA / DIPCS10 reactions restricted to H/C/N/O/F species (https://github.com/grimme-lab/GMTKN55).

Reads two checkouts (data only: struc.xyz, .CHRG, .UHF and the reaction file .res), branch v1 (the 2017
publication) and v2 (revised references), and writes species (geometry, charge, number of unpaired electrons)
and reactions (stoichiometry, reference in kcal/mol for v1 and v2).  Derived vertical species are added for the
teacher: the cation at the neutral geometry (G21IP molecules), the neutral at the anion geometry (G21EA molecules:
vertical detachment) and the dication at the neutral geometry (DIPCS10).

Usage: build_gmtkn55_ipea_manifest.py <GMTKN55 v1 checkout> <GMTKN55 v2 checkout> <output.json>
"""
import json
import re
import sys
from pathlib import Path

SUBSETS = ("G21IP", "G21EA", "DIPCS10")
ALLOWED = {"H", "C", "N", "O", "F"}
Z = dict(H=1, C=6, N=7, O=8, F=9)


def expand(pattern):
    m = re.match(r"^(.*)\{([^}]*)\}(.*)$", pattern)
    if not m:
        return [pattern]
    return [m.group(1) + part + m.group(3) for part in m.group(2).split(",")]


def reactions(root, subset):
    out = []
    for line in (root / subset / ".res").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line.startswith("$tmer "):
            continue
        tokens = line.split()[1:]
        species = [t.split("/$f")[0] for t in tokens[:tokens.index("x")] if "/$f" in t]
        names = [n for s in species for n in expand(s)]
        coeffs = [int(c) for c in tokens[tokens.index("x") + 1:tokens.index("$w")]]
        ref = float(tokens[tokens.index("$w") + 1])
        assert len(names) == len(coeffs), line
        out.append(dict(species=names, coefficients=coeffs, reference=ref))
    return out


def species(root, subset, name):
    d = root / subset / name
    lines = (d / "struc.xyz").read_text().splitlines()
    atoms = [line.split() for line in lines[2:2 + int(lines[0])]]
    charge = int((d / ".CHRG").read_text().split()[0]) if (d / ".CHRG").exists() else 0
    uhf = int((d / ".UHF").read_text().split()[0]) if (d / ".UHF").exists() else 0
    return dict(subset=subset, name=name, symbols=[a[0] for a in atoms], numbers=[Z.get(a[0], 0) for a in atoms],
                positions_ang=[[float(v) for v in a[1:4]] for a in atoms], charge=charge, unpaired=uhf)


def main():
    v1, v2, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    all_species, all_reactions = {}, []
    for subset in SUBSETS:
        r1 = {tuple(r["species"]): r for r in reactions(v1, subset)}
        r2 = {tuple(r["species"]): r for r in reactions(v2, subset)}
        for key in list(r1) + [k for k in r2 if k not in r1]:
            rec = r1.get(key) or r2[key]
            sp = [species(v2 if (v2 / subset / n).exists() else v1, subset, n) for n in key]
            if any(set(s["symbols"]) - ALLOWED for s in sp):
                continue
            for s in sp:
                all_species[f"{subset}/{s['name']}"] = s
            rid = f"{subset}/" + ",".join(key)
            row = dict(id=rid, subset=subset, species=[f"{subset}/{n}" for n in key], coefficients=rec["coefficients"],
                       reference_v1=r1[key]["reference"] if key in r1 else None,
                       reference_v2=r2[key]["reference"] if key in r2 else None, kind="adiabatic")
            # vertical companion (molecules only): ionized/attached species at the other geometry
            vertical = None
            if len(key) == 2 and len(sp[0]["numbers"]) > 1:
                if subset == "G21IP":          # {cation, neutral}: cation at the neutral geometry
                    vertical = (sp[0], sp[1])
                elif subset == "G21EA":        # {neutral, anion} or {anion-named, neutral}: neutral at anion geometry
                    neutral, anion = (sp[0], sp[1]) if sp[0]["charge"] == 0 else (sp[1], sp[0])
                    vertical = (neutral, anion)
                elif subset == "DIPCS10":      # {neutral, dication}: dication at the neutral geometry
                    neutral, dication = (sp[0], sp[1]) if sp[0]["charge"] == 0 else (sp[1], sp[0])
                    vertical = (dication, neutral)
            if vertical is not None:
                moved, frame = vertical
                vid = f"{subset}/{moved['name']}@{frame['name']}"
                all_species[vid] = dict(moved, name=f"{moved['name']}@{frame['name']}", symbols=frame["symbols"],
                                        numbers=frame["numbers"], positions_ang=frame["positions_ang"])
                names = [vid if n == f"{subset}/{moved['name']}" else n for n in row["species"]]
                row["vertical"] = dict(species=names, coefficients=row["coefficients"])
            all_reactions.append(row)
    out = dict(source="https://github.com/grimme-lab/GMTKN55 (branches v1, v2)", units="kcal/mol",
               species=all_species, reactions=all_reactions)
    output.write_text(json.dumps(out, indent=1))
    closed = [k for k, s in all_species.items() if s["unpaired"] == 0]
    print(len(all_reactions), "reactions,", len(all_species), "species,", len(closed), "closed shell:",
          {s: sum(r["subset"] == s for r in all_reactions) for s in SUBSETS})


if __name__ == "__main__":
    main()
