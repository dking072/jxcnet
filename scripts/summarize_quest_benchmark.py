#!/usr/bin/env python3
"""QUEST transfer benchmark tables: teacher (wB97X-D/def2-SVPD TDA) and model vs the QUEST TBEs (aug-cc-pVTZ).

Inputs: scripts/assign_quest_states.py output (QUEST states assigned to teacher roots; model roots through the
overlap matching of scripts/benchmark_quest_fidelity.py), optionally
  --liang    the per-excitation table of Liang, Feng, Hait, Head-Gordon, JCTC 18, 3460 (2022), SI ancillary files
             (TDA/aug-cc-pVTZ, Q-Chem), matched by molecule, irrep and TBE;
  --knysh    the Knysh et al. JCTC 20, 8152 (2024) chromophore table (Chromo-Summ, TD-DFT and TDA/aug-cc-pVTZ);
  --basis    directories of per-molecule wB97X-D TDA/RPA results with a larger basis (*.json, same machinery).
Prints Markdown tables; --json writes every number.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_OVERLAP = 0.5          # below: the model root matched to the teacher root is a different state
LIANG_NAMES = {"AcetyleneGS": "acetylene_1", "Aza-naphthalene": "azanaphthalene", "CO": "carbon_monoxide",
               "Carbonylfluoride": "carbonyl_fluoride", "Cyanoacetylene": "cyanoacetylene_1", "Cyanogen": "cyanogen_1",
               "DiazomethaneGS": "diazomethane_1", "Dimethylaminobenzonitrile": "dimethylaminobenzonitrile_1",
               "FormaldehydeGS": "formaldehyde_1", "KeteneGS": "ketene_1", "N-Phenylpyrrole": "phenyl-pyrrole_1",
               "Nitrodimethylaniline": "nitrodimethylaniniline", "Nitropyridine_N-Oxide": "nitropyridine_n-oxide",
               "NitrosomethaneGS": "nitrosomethane_1", "Twisted_N-Phenylpyrrole": "phenyl-pyrrole_2",
               "Twisted_Dimethylaminobenzonitrile": "dimethylaminobenzonitrile_2"}


def stats(errors):
    e = np.asarray([x for x in errors if x is not None], float)
    if not len(e):
        return dict(n=0)
    return dict(n=int(len(e)), mse=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                max=float(np.abs(e).max()))


def fmt(s):
    if not s.get("n"):
        return "0 | - | - | - | -"
    return "%d | %+.3f | %.3f | %.3f | %.2f" % (s["n"], s["mse"], s["mae"], s["rmse"], s["max"])


def size_group(heavy):
    return "1-2" if heavy <= 2 else "3-5" if heavy <= 5 else "6-9" if heavy <= 9 else "10-16"


def type_group(t):
    t = (t or "").strip()
    if t == "ppi":
        return "pi-pi*"
    if t in ("npi", "nspi", "spi", "nsi"):
        return "n-pi* / sigma-pi*"
    if re.match(r"^[np]i?[34][spd]", t) or t.startswith(("n3", "p3", "n4", "pis")):
        return "Rydberg (n/pi -> 3s,3p,3d)"
    return "other / n.d."


def model_valid(s):
    return s.get("model_ev") is not None and s.get("model_overlap", 0) >= MODEL_OVERLAP


def norm_label(label):
    s = label.replace('"', "''").replace("PI", "Pi").replace("^", "").replace("_", "").replace("{", "").replace("}", "")
    s = re.sub(r"^[13]", "", s.strip())
    m = re.match(r"(Sigma|Pi|Delta)([+-]?)([gu]?)([+-]?)", s)
    if m:
        return m.group(1) + (m.group(2) or m.group(4)) + m.group(3)
    return s


LIANG_MULTIPLICITY = "Singlet"


def load_liang(path):
    out = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["multiplicity"] != LIANG_MULTIPLICITY or r["is_emission_geometry"] == "yes" or r["duplicate_of_Q1_row"] == "yes":
            continue
        key = LIANG_NAMES.get(r["molecule"], r["molecule"].lower())
        out[key].append(dict(irrep=norm_label(r["final_state_symmetry"]), tbe=float(r["TBE_eV"]),
                             nature={"V": "V", "R": "R", "CT": "V"}.get(r["category_V_R_F_CT"]),
                             **{f: float(r[f"{f}_TDA_eV"]) for f in ("wB97X-D", "PBE0", "CAM-B3LYP")
                                if r.get(f"{f}_TDA_eV")}))
    return out


def load_knysh(path):
    """{(molecule, state label): {wB97X-D_TD, wB97X-D_TDA, PBE0_TD, PBE0_TDA}} from Chromo-Summ (tsv export)."""
    rows = [line.rstrip("\n").split("\t") for line in open(path)]
    header = next(r for r in rows if "Molecule" in r and "TBE/AVTZ" in r)
    idx = {name: [i for i, h in enumerate(header) if h == name] for name in ("wB97X-D", "PBE0", "CAM-BLYP")}
    out, molecule = {}, None
    for r in rows[rows.index(header) + 1:]:
        if len(r) <= max(i for v in idx.values() for i in v):
            continue
        molecule = r[header.index("Molecule")].strip() or molecule
        state = r[header.index("State")].strip()
        if not state:
            continue
        rec = {}
        for name, cols in idx.items():
            for tag, c in zip(("TD", "TDA"), cols):
                try:
                    rec[f"{name}_{tag}"] = float(r[c])
                except ValueError:
                    pass
        try:
            rec["tbe"] = float(r[header.index("TBE/AVTZ")])
        except ValueError:
            continue
        out.setdefault((molecule.lower().replace(" ", "").replace("-", ""), norm_label(state)), []).append(rec)
    return out


def table(title, groups, key, header="n | MSE | MAE | RMSE | max"):
    print(f"\n#### {title}\n\n| group | {header} |\n|---|---|---|---|---|---|")
    for name, rows in groups:
        print(f"| {name} | {fmt(stats([key(r) for r in rows]))} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("assignment", type=Path)
    p.add_argument("--liang", type=Path)
    p.add_argument("--triplet", action="store_true", help="triplet assignment (Liang triplet rows)")
    p.add_argument("--knysh", type=Path)
    p.add_argument("--basis", type=Path, action="append", default=[])
    p.add_argument("--mode", default="states", choices=("states", "states_order"))
    p.add_argument("--json", type=Path)
    p.add_argument("--csv", type=Path, help="per-state assignment table")
    a = p.parse_args()
    global LIANG_MULTIPLICITY
    if a.triplet:
        LIANG_MULTIPLICITY = "Triplet"
    molecules = json.loads(a.assignment.read_text())
    rows = []
    for m in molecules:
        for s in m[a.mode]:
            rows.append(dict(s, molecule=m["id"], heavy=m["heavy_atoms"], group=m["group"],
                             size=size_group(m["heavy_atoms"]), tgroup=type_group(s["type"])))
    out = {}
    if a.csv:
        conv = {m["id"]: m["convention"]["chosen"] for m in molecules}
        fields = ["molecule", "group", "convention", "state", "irrep", "nature", "type", "safe", "special", "tbe", "status",
                  "teacher_roots", "teacher_ev", "teacher_f", "f_cc3", "particle_diffuse", "model_ev", "model_overlap",
                  "flags", "outside_note"]
        with a.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({**r, "convention": conv[r["molecule"]], "flags": "; ".join(r.get("flags", [])),
                            "teacher_roots": " ".join(map(str, r.get("teacher_roots", [])))})
    # ---- counts ----
    status = defaultdict(int)
    for r in rows:
        status[r["status"].split(":")[0]] += 1
    print(f"## QUEST H/C/N/O/F closed-shell singlets ({len(molecules)} molecules, {len(rows)} states; mode {a.mode})\n")
    print("| status | n |\n|---|---|")
    for k, v in sorted(status.items()):
        print(f"| {k} | {v} |")
    excl = defaultdict(int)
    for r in rows:
        if r["status"].startswith("excluded"):
            excl[r["status"]] += 1
    for k, v in excl.items():
        print(f"| ({k}) | {v} |")
    assigned = [r for r in rows if r["status"] == "assigned"]
    outside = [r for r in rows if r["status"] == "outside"]
    considered = assigned + outside
    print("\n| category | considered | assigned | outside the 10 teacher roots |\n|---|---|---|---|")
    for name, sel in (("all", lambda r: True), ("valence", lambda r: r["nature"] == "V"),
                      ("Rydberg", lambda r: r["nature"] == "R"), ("mixed", lambda r: r["nature"] == "M"),
                      *[(f"heavy atoms {g}", (lambda g: lambda r: r["size"] == g)(g)) for g in ("1-2", "3-5", "6-9", "10-16")]):
        c = [r for r in considered if sel(r)]
        print(f"| {name} | {len(c)} | {sum(r['status'] == 'assigned' for r in c)} | {sum(r['status'] == 'outside' for r in c)} |")
    out["counts"] = dict(status=status, considered=len(considered), assigned=len(assigned), outside=len(outside))
    flagged = [r for r in assigned if any(f for f in r.get("flags", []) if not f.startswith(("model", "|teacher")))]
    clean = [r for r in assigned if r not in flagged]

    def groups(sel_rows):
        g = [("all", sel_rows), ("valence (V)", [r for r in sel_rows if r["nature"] == "V"]),
             ("Rydberg (R)", [r for r in sel_rows if r["nature"] == "R"]),
             ("mixed (M)", [r for r in sel_rows if r["nature"] == "M"]),
             ("safe = Y", [r for r in sel_rows if r["safe"] == "Y"]),
             ("safe = N", [r for r in sel_rows if r["safe"] == "N"]),
             ("safe unknown (BIO/CHROM)", [r for r in sel_rows if r["safe"] not in ("Y", "N")]),
             ("partial double (PD)", [r for r in sel_rows if r["special"] == "PD"]),
             ("charge transfer (wCT/sCT)", [r for r in sel_rows if (r["special"] or "").endswith("CT")])]
        g += [(f"heavy atoms {s}", [r for r in sel_rows if r["size"] == s]) for s in ("1-2", "3-5", "6-9", "10-16")]
        g += [(t, [r for r in sel_rows if r["tgroup"] == t]) for t in
              ("pi-pi*", "n-pi* / sigma-pi*", "Rydberg (n/pi -> 3s,3p,3d)", "other / n.d.")]
        g += [(f"subset {s}", [r for r in sel_rows if r["subset"] == s]) for s in ("MAIN", "BIO", "CHROM")]
        g += [("unflagged assignments", [r for r in sel_rows if r in clean])]
        return g
    table("Teacher (wB97X-D/def2-SVPD TDA) - TBE, eV", groups(assigned), lambda r: r["teacher_ev"] - r["tbe"])
    valid = [r for r in assigned if model_valid(r)]
    print(f"\nModel roots matched to the assigned teacher root with overlap >= {MODEL_OVERLAP}: "
          f"{len(valid)} / {len(assigned)} (>= 0.9: {sum(r['model_overlap'] >= 0.9 for r in valid)})")
    bad = defaultdict(int)
    for r in assigned:
        if not model_valid(r):
            bad[r["molecule"]] += 1
    print("Unmatched (model root is a different state): " + ", ".join(f"{k} {v}" for k, v in sorted(bad.items())))
    table("Model - teacher, eV (matched states)", groups(valid), lambda r: r["model_ev"] - r["teacher_ev"])
    table("Model - TBE, eV (matched states)", groups(valid), lambda r: r["model_ev"] - r["tbe"])
    table("Teacher - TBE on the same matched states, eV", groups(valid), lambda r: r["teacher_ev"] - r["tbe"])
    out["teacher_vs_tbe"] = {n: stats([r["teacher_ev"] - r["tbe"] for r in g]) for n, g in groups(assigned)}
    out["model_vs_teacher"] = {n: stats([r["model_ev"] - r["teacher_ev"] for r in g]) for n, g in groups(valid)}
    out["model_vs_tbe"] = {n: stats([r["model_ev"] - r["tbe"] for r in g]) for n, g in groups(valid)}
    # ---- database TD-DFT (Knysh 2024 CHROM: full TD-DFT/aug-cc-pVTZ, Gaussian16) on the same states ----
    chrom = [r for r in assigned if r["tddft"].get("wB97X-D") is not None]
    if chrom:
        print(f"\n#### QUEST-database TD-DFT/aug-cc-pVTZ (Knysh et al. 2024, CHROM) on the same {len(chrom)} assigned states, "
              "minus TBE, eV\n\n| method | n | MSE | MAE | RMSE | max |\n|---|---|---|---|---|---|")
        lines = [("teacher wB97X-D/def2-SVPD TDA", [r["teacher_ev"] - r["tbe"] for r in chrom]),
                 ("model", [r["model_ev"] - r["tbe"] if model_valid(r) else None for r in chrom])]
        for f in ("wB97X-D", "PBE0", "B3LYP", "tCAM-B3LYP", "M06-2X", "wB97X", "LC-wPBE"):
            lines.append((f"{f}/AVTZ full TD-DFT (database)", [r["tddft"][f] - r["tbe"] if f in r["tddft"] else None
                                                               for r in chrom]))
        if a.knysh:
            kn = load_knysh(a.knysh)
            for f, label in (("wB97X-D", "wB97X-D"), ("PBE0", "PBE0"), ("CAM-BLYP", "CAM-B3LYP")):
                vals = []
                for r in chrom:
                    recs = [x for x in kn.get((r["molecule"].split("_")[0].lower().replace("-", ""), norm_label(r["state"])), [])
                            if abs(x["tbe"] - r["tbe"]) < 0.02]
                    rec = recs[0] if len(recs) == 1 else None
                    vals.append(rec[f + "_TDA"] - r["tbe"] if rec and f + "_TDA" in rec else None)
                lines.append((f"{label}/AVTZ TDA (Knysh SI)", vals))
        for name, v in lines:
            print(f"| {name} | {fmt(stats(v))} |")
        out["chrom_database"] = {name: stats(v) for name, v in lines}
    # ---- Liang et al. 2022 (TDA/aug-cc-pVTZ) on the same states ----
    if a.liang:
        # Liang's irreps follow Q-Chem's axis convention (water n->3s is "1B2"), so states are matched by molecule
        # and TBE (2022 values, 0.01 eV) within 0.06 eV and the V/R nature; ties resolved by the irrep label.
        lg = load_liang(a.liang)
        matched, ambiguous = [], 0
        for r in assigned:
            cands = [x for x in lg.get(r["molecule"], []) if abs(x["tbe"] - r["tbe"]) < 0.06
                     and (x["nature"] is None or r["nature"] not in ("V", "R") or x["nature"] == r["nature"])]
            if r["group"] not in ("C2v", "D2h"):        # no axis-convention freedom: the irrep must agree
                cands = [x for x in cands if x["irrep"] == r["irrep"]]
            if len(cands) > 1:
                cands = [x for x in cands if x["irrep"] == r["irrep"]] or cands
            if len(cands) == 1:
                matched.append((r, cands[0]))
            elif cands:
                ambiguous += 1
        print(f"\n#### Liang et al. 2022 TDA/aug-cc-pVTZ on the same states ({len(matched)} assigned states matched by "
              f"molecule, TBE within 0.06 eV and V/R; {ambiguous} ambiguous skipped), minus the current TBE, eV")
        for label, sel in (("all", lambda r: True), ("valence", lambda r: r["nature"] == "V"),
                           ("Rydberg", lambda r: r["nature"] == "R")):
            sub = [(r, x) for r, x in matched if sel(r)]
            print(f"\n{label}:\n\n| method | n | MSE | MAE | RMSE | max |\n|---|---|---|---|---|---|")
            print(f"| teacher wB97X-D/def2-SVPD TDA | {fmt(stats([r['teacher_ev'] - r['tbe'] for r, _ in sub]))} |")
            print(f"| model | {fmt(stats([r['model_ev'] - r['tbe'] if model_valid(r) else None for r, _ in sub]))} |")
            for f in ("wB97X-D", "PBE0", "CAM-B3LYP"):
                print(f"| {f}/AVTZ TDA (Liang) | {fmt(stats([x[f] - r['tbe'] for r, x in sub if f in x]))} |")
            print(f"| teacher - Liang wB97X-D (basis + code) | "
                  f"{fmt(stats([r['teacher_ev'] - x['wB97X-D'] for r, x in sub if 'wB97X-D' in x]))} |")
            out.setdefault("liang", {})[label] = dict(
                teacher=stats([r["teacher_ev"] - r["tbe"] for r, _ in sub]),
                model=stats([r["model_ev"] - r["tbe"] if model_valid(r) else None for r, _ in sub]),
                **{f: stats([x[f] - r["tbe"] for r, x in sub if f in x]) for f in ("wB97X-D", "PBE0", "CAM-B3LYP")})
    # ---- basis-set context ----
    for d in a.basis:
        files = sorted(d.glob("*.json"))
        if not files:
            continue
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.assign_quest_states import assign, relabelings
        conv = {m["id"]: m["convention"]["chosen"] for m in molecules}
        man = {m["id"]: m for m in molecules}
        quest = {e["id"]: e for e in json.loads(Path("data/manifests/quest_hcnof_singlets_20261010.json").read_text())}
        res = defaultdict(list)
        for f in files:
            row = json.loads(f.read_text())
            if row["id"] not in man:
                continue
            for method in ("tda", "rpa"):
                if method not in row:
                    continue
                an = row[method]["analysis"]
                relabel = relabelings(an["group"])[conv[row["id"]]]
                # order mode: with a converged diffuse basis the Rydberg states sit at their physical energies
                # (and valence-Rydberg mixed states defeat the def2-SVPD diffuse-population classifier)
                for s in assign(quest[row["id"]], an, None, relabel, mode="order"):
                    if s["status"] == "assigned":
                        res[(method, row["id"], s["state"], s["tbe"])] = s["teacher_ev"]
        basis = json.loads(files[0].read_text())["basis"]
        print(f"\n#### wB97X-D/{basis} ({len(files)} molecules, CPU PySCF) vs the def2-SVPD teacher on common assigned "
              "states, eV\n\n| set | n | MSE | MAE | RMSE | max |\n|---|---|---|---|---|---|")
        common = [r for r in assigned if ("tda", r["molecule"], r["state"], r["tbe"]) in res]
        for label, sel in (("all", lambda r: True), ("valence", lambda r: r["nature"] == "V"),
                           ("Rydberg", lambda r: r["nature"] == "R")):
            c = [r for r in common if sel(r)]
            print(f"| {label}: def2-SVPD TDA - TBE | {fmt(stats([r['teacher_ev'] - r['tbe'] for r in c]))} |")
            print(f"| {label}: {basis} TDA - TBE | {fmt(stats([res[('tda', r['molecule'], r['state'], r['tbe'])] - r['tbe'] for r in c]))} |")
            print(f"| {label}: {basis} TDDFT - TBE | {fmt(stats([res.get(('rpa', r['molecule'], r['state'], r['tbe'])) - r['tbe'] if ('rpa', r['molecule'], r['state'], r['tbe']) in res else None for r in c]))} |")
            print(f"| {label}: def2-SVPD - {basis} (TDA basis shift) | {fmt(stats([r['teacher_ev'] - res[('tda', r['molecule'], r['state'], r['tbe'])] for r in c]))} |")
            print(f"| {label}: model - TBE | {fmt(stats([r['model_ev'] - r['tbe'] if model_valid(r) else None for r in c]))} |")
        # states found with the larger basis but outside the teacher's 10 roots
        extra = [k for k in res if k[0] == "tda" and not any(r["molecule"] == k[1] and r["state"] == k[2] and r["tbe"] == k[3]
                                                            for r in assigned)]
        print(f"\n{len(extra)} QUEST states assigned with {basis} (TDA) are outside or unassigned for the def2-SVPD teacher.")
        if a.liang:
            lg = load_liang(a.liang)
            agree = []
            for k, v in res.items():
                if k[0] != "tda":
                    continue
                c = [x for x in lg.get(k[1], []) if abs(x["tbe"] - k[3]) < 0.06]
                if len(c) == 1:
                    agree.append(v - c[0]["wB97X-D"])
            if agree:
                agree = np.abs(agree)
                print(f"This work's wB97X-D/{basis} TDA vs Liang et al. (Q-Chem) on {len(agree)} common states: "
                      f"median |diff| {np.median(agree):.3f} eV, {np.sum(agree < 0.02)} within 0.02 eV, max {agree.max():.2f} eV")
        out.setdefault("basis", {})[basis] = dict(common=len(common))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
