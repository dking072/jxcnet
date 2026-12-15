#!/usr/bin/env python3
"""CP2K runs of the M2 controls: the teacher's own numerical error (B3), CP2K ADMM accuracy and MD-step cost
(A2 / F2), on exact PBEh(40)-rVV10 W64 records (12.42 A cells).

Settings (CP2K 8.1; inputs from scripts/cp2k_pbeh40_teacher.force_eval, SCREEN_ON_INITIAL_P F from the atomic guess):
  deposited         NN10 + SPLINE2_SMOOTH, 400 Ry (the published inputs)
  plain400          no smoothing, 400 Ry
  plain900          no smoothing, 900 Ry (the teacher: reproduces the exact records to 0.2 mHa / 2.5 meV/A)
  <s>_admm          <s> with ADMM (Guidon et al. 2010): auxiliary basis cFIT3, BASIS_PROJECTION, MO_DIAG purification,
                    PBEX exchange correction
  <s>_admmp         the same with cpFIT3

Modes
  sp       ENERGY_FORCE single points: <out>/<record stem>/<setting>/input.inp
  md       NVE MD timing (RUN_TYPE MD, 0.5 fs, ASPC, velocities from 300 K) from a record geometry:
           <out>/md/<setting>/input.inp
  born     Born-charge displacements (D4): for the atoms of --waters, +-h bohr along x, y, z, ENERGY runs with the
           Berry-phase cell dipole (&MOMENTS PERIODIC), restarted from --wfn (the undisplaced plain900 wavefunction):
           <out>/born_<setting>/<atom>_<axis><sign>/input.inp;  collect-born: Z*_A,ij = dM_i/dR_Aj
  collect  energies / forces of finished single points against the record (exact), the teacher (plain900) and,
           optionally, the model forces of scripts/controls_m2_runtime.py (--model JSONL with s0_forces)
  translate          rigid translations of a record (--vectors, bohr; atoms wrapped into the cell, order kept):
                     <out>/<record stem>_t<k>/<setting>/input.inp
  collect-translate  forces / energies of each translated run against the untranslated single point of the same
                     setting (<base>/<record stem>/<setting>, the sp layout): CP2K's own translation variance
  collect-md         seconds per MD step of the md runs (<out>/md/<setting>/output.log, "MD| CPU time per MD step"
                     per step) and SCF cycles per step; steady state = the mean over the last two steps
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

MEV = 27211.386245988 / 0.529177210903
ADMM = """    &AUXILIARY_DENSITY_MATRIX_METHOD
      METHOD BASIS_PROJECTION
      ADMM_PURIFICATION_METHOD MO_DIAG
      EXCH_SCALING_MODEL NONE
      EXCH_CORRECTION_FUNC PBEX
    &END AUXILIARY_DENSITY_MATRIX_METHOD
"""


def settings_input(numbers, positions, setting, *, potential_file, max_memory, force_print=True, wfn=None):
    from scripts.cp2k_pbeh40_teacher import FORCES, force_eval
    base, _, admm = setting.partition("_")
    restart = dict(guess="RESTART", wfn=str(wfn), screen_initial=True) if wfn else dict(screen_initial=False)
    text = force_eval(numbers, positions, grid=base, potential_file=potential_file, max_memory=max_memory,
                      force_print=FORCES if force_print else "", **restart)
    if admm:
        aux = {"admm": "cFIT3", "admmp": "cpFIT3"}[admm]
        text = text.replace("    BASIS_SET_FILE_NAME BASIS_MOLOPT\n",
                            "    BASIS_SET_FILE_NAME BASIS_MOLOPT\n    BASIS_SET_FILE_NAME BASIS_ADMM\n", 1)
        text = text.replace("  &DFT\n", "  &DFT\n" + ADMM, 1)
        text = text.replace("      BASIS_SET DZVP-GTH\n", f"      BASIS_SET DZVP-GTH\n      BASIS_SET AUX_FIT {aux}\n")
    return text


def load_geometry(path):
    with np.load(path) as z:
        numbers, pos, cell = np.asarray(z["atomic_numbers"]), np.asarray(z["positions_angstrom"]), \
            np.asarray(z["cell_angstrom"])
    if not np.allclose(cell, np.eye(3) * 12.42, atol=2e-3):
        raise ValueError(f"{path}: cell {np.diag(cell)} is not the 12.42 A box of the CP2K templates")
    return numbers, pos


def parse(directory, natm):
    """Energies (total, XC, HFX, rVV10) and forces [natm, 3] (Ha/bohr) of a finished single point."""
    out = {}
    text = (directory / "output.log").read_text()
    for key, name in {"Exchange-correlation energy:": "xc", "Hartree-Fock Exchange energy:": "hfx",
                      "Dispersion energy:": "rvv10"}.items():
        vals = [float(l.split()[-1]) for l in text.splitlines() if l.strip().startswith(key)]
        if vals:
            out[name] = vals[-1]
    tot = [float(l.split()[-1]) for l in text.splitlines() if "ENERGY| Total FORCE_EVAL" in l]
    out["total"] = tot[-1] if tot else None
    steps = re.findall(r"SCF run converged in\s+(\d+) steps", text)
    out["scf_steps"] = int(steps[-1]) if steps else None
    m = re.findall(r"CP2K\s+1\s+1\.0\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", text)
    out["cp2k_total_seconds"] = float(m[-1][1]) if m else None
    fsrc = directory / "forces.dat"
    lines = (fsrc.read_text() if fsrc.exists() else text).splitlines()
    idx = [k for k, l in enumerate(lines) if "ATOMIC FORCES in [a.u.]" in l][-1]
    out["forces"] = np.array([[float(x) for x in l.split()[3:6]] for l in lines[idx + 3: idx + 3 + natm]])
    return out


def water_atoms(numbers, pos, w, box=12.42):
    oxy = np.nonzero(np.asarray(numbers) == 8)[0]
    o = int(oxy[w])
    d = pos - pos[o]
    d -= np.round(d / box) * box
    dist = np.linalg.norm(d, axis=1)
    return [o] + [int(i) for i in np.argsort(dist) if numbers[i] == 1][:2]


def born(a):
    from scripts.cp2k_pbeh40_teacher import HEAD, MOMENTS, force_eval
    numbers, pos = load_geometry(a.records[0])
    bohr = 0.529177210903
    setting = a.settings[0]
    root = a.out / f"born_{setting}"
    atoms = [x for w in a.waters for x in water_atoms(numbers, pos, w)]
    if a.mode == "born":
        moments = MOMENTS.replace("      &EACH\n        MD {every}\n      &END EACH\n", "")
        for atom in atoms:
            for j, axis in enumerate("xyz"):
                for sgn, tag in ((1, "p"), (-1, "m")):
                    d = root / f"{atom}_{axis}{tag}"
                    d.mkdir(parents=True, exist_ok=True)
                    q = pos.copy()
                    q[atom, j] += sgn * a.h * bohr
                    text = force_eval(numbers, q, grid=setting, potential_file=a.potential_file,
                                      max_memory=a.max_memory, guess="RESTART", wfn=str(a.wfn),
                                      screen_initial=True, dft_print=moments)
                    (d / "input.inp").write_text(HEAD.format(project="born", run_type="ENERGY", walltime="") + text)
        print(json.dumps(dict(written=str(root), atoms=atoms)))
        return
    from scripts.cp2k_pbeh40_teacher import parse_dipoles
    debye = 0.393430307                      # e bohr per Debye
    quantum = 2.0 * 12.42 / bohr             # e bohr
    rows = []
    for atom in atoms:
        z = np.zeros((3, 3))
        for j, axis in enumerate("xyz"):
            m = {}
            for tag in ("p", "m"):
                dip = parse_dipoles(root / f"{atom}_{axis}{tag}" / "dipole.dat")[-1] * debye
                m[tag] = dip
            delta = m["p"] - m["m"]
            delta -= np.round(delta / quantum) * quantum
            z[:, j] = delta / (2.0 * a.h)
        rows.append(dict(atom=atom, element=int(numbers[atom]), born_charge=z.tolist(), trace_third=float(np.trace(z) / 3)))
        print(json.dumps(rows[-1]), flush=True)
    if a.output:
        a.output.write_text(json.dumps(rows, indent=1))


def collect_translate(a):
    """Each translated run (<out>/<stem>_t<k>/<setting>) against the untranslated one (<base>/<stem>/<setting>):
    force RMS / max change (meV/A; the atom order is kept, so forces compare directly) and the energy change."""
    rows = []
    for rec in a.records:
        with np.load(rec) as z:
            natm = len(z["atomic_numbers"])
        for s in a.settings:
            base = parse(a.base / rec.stem / s, natm)
            for t in sorted(a.out.glob(f"{rec.stem}_t*")):
                c = parse(t / s, natm)
                d = c["forces"] - base["forces"]
                vector = (t / s / "translation_bohr.txt").read_text().strip()
                rows.append(dict(record=rec.stem, setting=s, vector_bohr=vector,
                                 force_rms_mev_per_ang=float(np.sqrt((d ** 2).mean()) * MEV),
                                 force_max_mev_per_ang=float(np.abs(d).max() * MEV),
                                 energy_mha=1000 * (c["total"] - base["total"]),
                                 net_force_mev_per_ang=float(np.linalg.norm(c["forces"].sum(0)) * MEV),
                                 base_net_force_mev_per_ang=float(np.linalg.norm(base["forces"].sum(0)) * MEV),
                                 scf_steps=c["scf_steps"]))
                print(json.dumps(rows[-1]), flush=True)
    a.output.write_text(json.dumps(rows, indent=1))


def collect_md(a):
    rows = []
    for s in a.settings:
        text = (a.out / "md" / s / "output.log").read_text()
        per_step = [float(l.split()[-2]) for l in text.splitlines() if "MD| CPU time per MD step" in l]
        cycles = [int(c) for c in re.findall(r"SCF run converged in\s+(\d+) steps", text)]
        rows.append(dict(setting=s, seconds_per_step=per_step, scf_cycles=cycles,
                         steady_seconds_per_step=float(np.mean(per_step[-2:])) if len(per_step) >= 2 else None))
        print(json.dumps(rows[-1]), flush=True)
    a.output.write_text(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("sp", "md", "collect", "born", "collect-born", "translate", "collect-translate", "collect-md"):
        q = sub.add_parser(name)
        q.add_argument("--records", type=Path, nargs="+", required=name != "collect-md")
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--settings", nargs="+", default=["deposited", "plain900"])
        q.add_argument("--potential-file", default="GTH_PBE0_UZH_H_O")
        q.add_argument("--max-memory", type=int, default=2500, help="HFX in-core storage per MPI rank (MiB)")
        if name == "md":
            q.add_argument("--steps", type=int, default=5)
        if name == "translate":
            q.add_argument("--vectors", nargs="+", required=True, help="x,y,z in bohr")
            q.add_argument("--wfn-dir", type=Path, default=None,
                           help="restart from <wfn-dir>/<setting>/sp_<setting>-RESTART.wfn (the untranslated run)")
        if name in ("born", "collect-born"):
            q.add_argument("--waters", type=int, nargs="+", default=[0])
            q.add_argument("--h", type=float, default=0.01, help="bohr")
            q.add_argument("--wfn", type=Path, default=None)
            q.add_argument("--output", type=Path, default=None)
        if name == "collect":
            q.add_argument("--model", type=Path, nargs="*", default=[], help="runtime JSONL rows with s0_forces")
            q.add_argument("--output", type=Path, required=True)
        if name == "collect-translate":
            q.add_argument("--base", type=Path, required=True, help="root of the untranslated single points (sp)")
            q.add_argument("--output", type=Path, required=True)
        if name == "collect-md":
            q.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "sp":
        for rec in a.records:
            numbers, pos = load_geometry(rec)
            for s in a.settings:
                d = a.out / rec.stem / s
                d.mkdir(parents=True, exist_ok=True)
                from scripts.cp2k_pbeh40_teacher import HEAD
                (d / "input.inp").write_text(HEAD.format(project=f"sp_{s}", run_type="ENERGY_FORCE", walltime="")
                                             + settings_input(numbers, pos, s, potential_file=a.potential_file,
                                                              max_memory=a.max_memory))
                print(json.dumps(dict(written=str(d))))
    elif a.mode == "md":
        from scripts.cp2k_pbeh40_teacher import HEAD
        numbers, pos = load_geometry(a.records[0])
        for s in a.settings:
            d = a.out / "md" / s
            d.mkdir(parents=True, exist_ok=True)
            motion = f"""&MOTION
  &MD
    ENSEMBLE NVE
    STEPS {a.steps}
    TIMESTEP 0.5
    TEMPERATURE 300
  &END MD
&END MOTION
"""
            (d / "input.inp").write_text(HEAD.format(project=f"md_{s}", run_type="MD", walltime="") + motion
                                         + settings_input(numbers, pos, s, potential_file=a.potential_file,
                                                          max_memory=a.max_memory, force_print=False))
            print(json.dumps(dict(written=str(d))))
    elif a.mode == "translate":
        from scripts.cp2k_pbeh40_teacher import HEAD
        numbers, pos = load_geometry(a.records[0])
        for k, vec in enumerate(a.vectors):
            t = np.array([float(v) for v in vec.split(",")]) * 0.529177210903
            q = pos + t
            q -= np.floor(q / 12.42) * 12.42
            for s_ in a.settings:
                d = a.out / f"{a.records[0].stem}_t{k}" / s_
                d.mkdir(parents=True, exist_ok=True)
                wfn = None if a.wfn_dir is None else a.wfn_dir / s_ / f"sp_{s_}-RESTART.wfn"
                (d / "input.inp").write_text(HEAD.format(project=f"sp_{s_}", run_type="ENERGY_FORCE", walltime="")
                                             + settings_input(numbers, q, s_, potential_file=a.potential_file,
                                                              max_memory=a.max_memory, wfn=wfn))
                (d / "translation_bohr.txt").write_text(vec + "\n")
                print(json.dumps(dict(written=str(d), vector_bohr=vec)))
    elif a.mode in ("born", "collect-born"):
        born(a)
    elif a.mode == "collect-translate":
        collect_translate(a)
    elif a.mode == "collect-md":
        collect_md(a)
    else:
        model = {}
        for path in a.model:
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r.get("transform") == "none" and "s0_forces" in r:
                    model[Path(r["record"]).stem] = np.asarray(r["s0_forces"])
        rows = []
        for rec in a.records:
            with np.load(rec) as z:
                exact = dict(f=np.asarray(z["forces_total_ha_per_bohr"]), e=float(z["energy_total_ha"]),
                             xc=float(z["energy_semilocal_xc_ha"]), hfx=float(z["energy_exact_exchange_weighted_ha"]),
                             rvv10=float(z["energy_rvv10_ha"]), numbers=np.asarray(z["atomic_numbers"]))
            natm = len(exact["numbers"])
            runs = {}
            for s in a.settings:
                d = a.out / rec.stem / s
                try:
                    runs[s] = parse(d, natm)
                except (FileNotFoundError, IndexError):
                    continue
            rms = lambda x: float(np.sqrt((x ** 2).mean()) * MEV)  # noqa: E731
            for s, c in runs.items():
                row = dict(record=rec.stem, setting=s, scf_steps=c["scf_steps"], seconds=c["cp2k_total_seconds"],
                           energy_minus_exact_mha=1000 * (c["total"] - exact["e"]) if c["total"] else None,
                           xc_minus_exact_mha=1000 * (c["xc"] - exact["xc"]) if "xc" in c else None,
                           hfx_minus_exact_mha=1000 * (c["hfx"] - exact["hfx"]) if "hfx" in c else None,
                           force_vs_exact=rms(c["forces"] - exact["f"]),
                           net_force_mev_per_ang=float(np.linalg.norm(c["forces"].sum(0)) * MEV))
                if "plain900" in runs and s != "plain900":
                    row["force_vs_teacher"] = rms(c["forces"] - runs["plain900"]["forces"])
                    if runs["plain900"]["total"] and c["total"]:
                        row["energy_minus_teacher_mha"] = 1000 * (c["total"] - runs["plain900"]["total"])
                if rec.stem in model:
                    row["model_vs_this"] = rms(model[rec.stem] - c["forces"])
                rows.append(row)
                print(json.dumps(row), flush=True)
            if rec.stem in model:
                rows.append(dict(record=rec.stem, setting="model", force_vs_exact=rms(model[rec.stem] - exact["f"])))
                print(json.dumps(rows[-1]), flush=True)
        a.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
