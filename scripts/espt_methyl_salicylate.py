#!/usr/bin/env python3
"""Excited-state intramolecular proton transfer (ESIPT) in methyl salicylate: model vs teacher.

Model: the linear runtime (accepted checkpoint, J grid, no ML-J), S0 and TDA-S1 total energies (ground_energy_ha /
energy_ha readout) and analytic forces.  Teacher: GPU4PySCF wB97X-D/def2-SVPD RKS / TDA (grid 4) with the same CHG
dispersion.  Both drive the same ASE optimizers:

1. S0 minimum (enol, O-H...O=C hydrogen bond) and the vertical S1 (absorption);
2. unconstrained S1 relaxation from the Franck-Condon point: does the phenolic proton move to the carbonyl O
   (ESIPT, keto*)?  Emission S1 -> S0 at the S1 minimum, Stokes shift;
3. S1-relaxed scan along d = r(O_phenol-H) - r(O_carbonyl-H) (ASE FixInternals), S0 and S1 energies at each point,
   by continuation outward from the S1 minimum (or from another run's geometries: --start-from);
4. keto*: unconstrained S1 optimization from the largest-d scan point, keto emission, S0 relaxed from keto*.

Usage: espt_methyl_salicylate.py <checkpoint> --output espt.json [--which model teacher] [--stages minima scan keto]
       [--scan -0.8 0.8 9 | --points ...] [--start-from model.json]   (resumes from an existing --output)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
SMILES = "COC(=O)c1ccccc1O"


def enol_geometry(seed=7, smiles=SMILES):
    """RDKit/MMFF conformer with the intramolecular O-H...O=C bond; atom roles (phenolic O, H, carbonyl O)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=30, randomSeed=seed)
    AllChem.MMFFOptimizeMoleculeConfs(mol)
    o_phenol = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs(includeNeighbors=True) == 1)
    h = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_phenol).GetNeighbors() if n.GetSymbol() == "H")
    o_carbonyl = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and any(
        b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()))
    best = min(ids, key=lambda c: np.linalg.norm(mol.GetConformer(c).GetAtomPosition(h)
                                                  - mol.GetConformer(c).GetAtomPosition(o_carbonyl)))
    positions = np.array(mol.GetConformer(best).GetPositions())
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return numbers, positions, dict(o_phenol=o_phenol, h=h, o_carbonyl=o_carbonyl)


class Model:
    def __init__(self, checkpoint):
        import torch
        from scripts.check_qm9_cs_dense_scf import load_model
        from scripts.check_qm9_cs_linear_runtime import configure
        self.torch = torch
        self.model = load_model(checkpoint)
        self.options = configure(self.model, "linear")

    def __call__(self, numbers, positions, state):
        from scripts.qm9_cs_excited_force import ground_and_excited_forces
        from scripts.qm9_cs_runtime import GeometryContext
        from scripts.qm9_cs_tda import QM9TDA
        ctx = GeometryContext(self.model, numbers, positions, k0_mode="pair_ri", one_electron=self.options["one_electron"])
        scf = ctx.scf(tolerance=5e-7, solver=self.options["solver"], lindep_threshold=self.options.get("lindep"))
        tda = QM9TDA(ctx, scf)
        roots = tda.solve(roots=3, tolerance=1e-5, maximum_subspace=160)
        omegas = [float(w) * HA_EV for w in roots.eigenvalues]
        amplitudes = roots.eigenvectors[[0]] if state == 1 else self.torch.zeros(0, 1, 1, device=ctx.device)
        out, _ = ground_and_excited_forces(ctx, scf, tda, amplitudes)
        e = out[0]["energy_ha"] if state == 1 else out[0]["ground_energy_ha"]
        return e, out[0]["force"] / BOHR_ANG, dict(ground_ha=out[0]["ground_energy_ha"], roots_ev=omegas)


class Teacher:
    def __call__(self, numbers, positions, state):
        import cupy as cp
        from gpu4pyscf import dft
        from model.hybrid.chg_dispersion import chg_dispersion
        from model.integrals.one_electron import build_mol
        mol = build_mol(tuple(numbers), np.asarray(positions) / BOHR_ANG, "def2-svpd")
        mf = dft.RKS(mol, xc="wb97xd")
        mf.grids.level = 4
        mf.conv_tol = 1e-10
        mf.verbose = 0
        mf.kernel()
        td = mf.TDA()
        td.nstates = 3
        td.verbose = 0
        td.kernel()
        omegas = [float(w) * HA_EV for w in cp.asnumpy(cp.asarray(td.e))]
        if state == 1:
            g = cp.asnumpy(td.nuc_grad_method().kernel(state=1))
            e = float(mf.e_tot) + float(cp.asnumpy(cp.asarray(td.e))[0])
        else:
            g = cp.asnumpy(mf.nuc_grad_method().kernel())
            e = float(mf.e_tot)
        disp = chg_dispersion(mol.atom_charges(), mol.atom_coords())
        e += float(disp.energy_ha)
        force = -(np.asarray(g) + np.asarray(disp.gradient_ha_per_bohr)) / BOHR_ANG
        return e, force, dict(ground_ha=float(mf.e_tot) + float(disp.energy_ha), roots_ev=omegas)


def calculator(engine, numbers, state, log):
    from ase.calculators.calculator import Calculator, all_changes

    class Engine(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f, info = engine(numbers, self.atoms.get_positions(), state)
            self.results = dict(energy=e * HA_EV, forces=np.asarray(f) * HA_EV)
            log.append(dict(state=state, energy_ha=e, **info))
    return Engine()


def place_on_d(positions, roles, d, iterations=50):
    """Move the proton (only) by Newton steps along grad d to r(O_phenol-H) - r(O_carbonyl-H) = d."""
    x = np.array(positions, dtype=float)
    o1, o2, h = x[roles["o_phenol"]], x[roles["o_carbonyl"]], x[roles["h"]].copy()
    for _ in range(iterations):
        v1, v2 = h - o1, h - o2
        value = np.linalg.norm(v1) - np.linalg.norm(v2)
        if abs(value - d) < 1e-10:
            break
        g = v1 / np.linalg.norm(v1) - v2 / np.linalg.norm(v2)
        h = h + (d - value) * g / max(float(g @ g), 1e-6)
    x[roles["h"]] = h
    return x


def optimize(engine, numbers, positions, state, roles, *, fixed_d=None, fmax=0.02, steps=200):
    from ase import Atoms
    from ase.constraints import FixInternals
    from ase.optimize import BFGS
    if fixed_d is not None:
        # put the proton on the constraint surface first: BFGS stops at once (the constraint never applied) when the
        # projected forces of a converged neighbour of the scan are already below fmax
        positions = place_on_d(positions, roles, fixed_d)
    atoms = Atoms(numbers=numbers, positions=positions)
    log = []
    if fixed_d is not None:
        atoms.set_constraint(FixInternals(bondcombos=[[fixed_d, [[roles["o_phenol"], roles["h"], 1.0],
                                                                [roles["o_carbonyl"], roles["h"], -1.0]]]]))
    atoms.calc = calculator(engine, numbers, state, log)
    opt = BFGS(atoms, logfile=None, maxstep=0.1)
    converged = opt.run(fmax=fmax, steps=steps)
    x = atoms.get_positions()
    d_oh = float(np.linalg.norm(x[roles["o_phenol"]] - x[roles["h"]]))
    d_ho = float(np.linalg.norm(x[roles["o_carbonyl"]] - x[roles["h"]]))
    return dict(converged=bool(converged), steps=opt.nsteps, positions=x.tolist(), r_ophenol_h=d_oh,
                r_ocarbonyl_h=d_ho, energy_ha=log[-1]["energy_ha"], ground_ha=log[-1]["ground_ha"],
                roots_ev=log[-1]["roots_ev"])


def single_point(engine, numbers, positions, state):
    e, f, info = engine(numbers, positions, state)
    return dict(energy_ha=e, **info)


def d_coordinate(positions, roles):
    x = np.asarray(positions)
    return float(np.linalg.norm(x[roles["o_phenol"]] - x[roles["h"]])
                 - np.linalg.norm(x[roles["o_carbonyl"]] - x[roles["h"]]))


def continuation_order(points, d_start):
    """Scan order outward from d_start: (d, neighbour d or None) with the neighbour already done."""
    points = sorted(points)
    up = [d for d in points if d >= d_start - 1e-9]
    down = [d for d in points if d < d_start - 1e-9][::-1]
    order = []
    for branch in (up, down):
        prev = None
        for d in branch:
            order.append((d, prev))
            prev = d
    return order


def lookup_scan(source, d):
    for row in (source or {}).get("scan", []):
        if abs(row["d"] - d) < 1e-6 and "positions" in row:
            return np.asarray(row["positions"])
    return None


def run_engine(engine, which, numbers, start, roles, result, a, write):
    """Stages (resumable: an existing entry of result[which] is kept):
    minima : S0 minimum + vertical S1 (absorption); S1 relaxed from the Franck-Condon point; emission, Stokes shift
    scan   : S1-relaxed scan along d (FixInternals), S0 at each S1-relaxed geometry; each point starts from the
             --start-from run's geometry at the same d if given, else from the converged neighbour (continuation
             outward from the S1 minimum)
    keto   : unconstrained S1 optimization from the largest-d scan geometry (keto*), keto emission; S0 relaxed
             from keto* (is the ground-state keto tautomer a minimum?)"""
    r = result.setdefault(which, {})
    source = a.start_source.get(which) if a.start_source else None
    if "minima" in a.stages and "s0_min" not in r:
        x_start = np.asarray(source["s0_min"]["positions"]) if source and "s0_min" in source else start
        r["s0_min"] = optimize(engine, numbers, x_start, 0, roles)
        r["absorption_ev"] = r["s0_min"]["roots_ev"][0]
        x0 = np.asarray(r["s0_min"]["positions"])
        r["s1_relaxed"] = optimize(engine, numbers, x0, 1, roles)     # from this engine's own Franck-Condon point
        x1 = np.asarray(r["s1_relaxed"]["positions"])
        r["s0_at_s1_min"] = single_point(engine, numbers, x1, 0)
        r["emission_ev"] = (r["s1_relaxed"]["energy_ha"] - r["s0_at_s1_min"]["energy_ha"]) * HA_EV
        r["stokes_shift_ev"] = r["absorption_ev"] - r["emission_ev"]
        r["esipt"] = r["s1_relaxed"]["r_ocarbonyl_h"] < r["s1_relaxed"]["r_ophenol_h"]
        print(json.dumps({which: {k: v for k, v in r.items() if not isinstance(v, (dict, list))}}), flush=True)
        write()
    for stage, state, key, anchor_key in (("scan", 1, "scan", "s1_relaxed"), ("scan0", 0, "scan_s0", "s0_min")):
        if stage not in a.stages:
            continue
        # scan   : S1-relaxed constrained scan along d, S0 single point at each geometry
        # scan0  : S0-relaxed constrained scan along d, S1 (TDA) single point at each geometry
        points = a.points if a.points else list(np.round(np.linspace(a.scan[0], a.scan[1], int(a.scan[2])), 6))
        if a.point_task is not None:              # array jobs: one scan point per task
            points = [points[a.point_task]]
        done = {round(row["d"], 6): row for row in r.get(key, [])}
        if anchor_key in r:
            x_anchor = np.asarray(r[anchor_key]["positions"]); d_anchor = d_coordinate(x_anchor, roles)
        elif source and anchor_key in source:
            x_anchor = np.asarray(source[anchor_key]["positions"]); d_anchor = d_coordinate(x_anchor, roles)
        else:
            x_anchor, d_anchor = start, d_coordinate(start, roles)
        for d, prev in continuation_order(points, d_anchor):
            if round(d, 6) in done and (done[round(d, 6)]["converged"] or not a.retry_unconverged):
                continue
            x_start = lookup_scan(source, d) if state == 1 else None
            if x_start is None:
                x_start = np.asarray(done[round(prev, 6)]["positions"]) if prev is not None and round(prev, 6) in done \
                    else x_anchor
            try:
                o = optimize(engine, numbers, x_start, state, roles, fixed_d=float(d), steps=a.scan_steps)
                other = single_point(engine, numbers, np.asarray(o["positions"]), 1 - state)
            except Exception as error:   # noqa: BLE001  (e.g. no SCF convergence at an extreme point): skip it
                print(json.dumps(dict(which=which, stage=stage, d=float(d), error=repr(error)[:300])), flush=True)
                continue
            energies = {f"s{state}_ha": o["energy_ha"], f"s{1 - state}_ha": other["energy_ha"]}
            row = dict(d=float(d), **energies, converged=o["converged"],
                       steps=o["steps"], r_ophenol_h=o["r_ophenol_h"], r_ocarbonyl_h=o["r_ocarbonyl_h"],
                       roots_ev=o["roots_ev"], positions=o["positions"])
            done[round(d, 6)] = row
            r[key] = sorted(done.values(), key=lambda q: q["d"])
            print(json.dumps(dict(which=which, stage=stage, **{k: v for k, v in row.items() if k != "positions"})),
                  flush=True)
            write()
    if "keto" in a.stages and "keto_s1" not in r:
        if a.keto_from_d is not None:
            x_start = lookup_scan(r, a.keto_from_d)
            if x_start is None:
                x_start = lookup_scan(source, a.keto_from_d)
        elif source and "keto_s1" in source:
            x_start = np.asarray(source["keto_s1"]["positions"])
        else:
            # the lowest S1 scan point on the keto side (d > 0) away from S1/S0 near-degeneracies (gap > 2 eV)
            rows = [q for q in r.get("scan", []) if q["converged"] and q["d"] > 0
                    and (q["s1_ha"] - q["s0_ha"]) * HA_EV > 2.0]
            x_start = np.asarray(min(rows, key=lambda q: q["s1_ha"])["positions"])
        r["keto_s1"] = optimize(engine, numbers, x_start, 1, roles)
        xk = np.asarray(r["keto_s1"]["positions"])
        r["s0_at_keto_s1"] = single_point(engine, numbers, xk, 0)
        r["keto_emission_ev"] = (r["keto_s1"]["energy_ha"] - r["s0_at_keto_s1"]["energy_ha"]) * HA_EV
        r["keto_is_tautomer"] = r["keto_s1"]["r_ocarbonyl_h"] < r["keto_s1"]["r_ophenol_h"]
        r["keto_s0_relaxed"] = optimize(engine, numbers, xk, 0, roles)
        print(json.dumps({which: dict(keto_emission_ev=r["keto_emission_ev"], keto_is_tautomer=r["keto_is_tautomer"],
                                      keto_s1_d=d_coordinate(xk, roles),
                                      keto_s0_relaxed_d=d_coordinate(r["keto_s0_relaxed"]["positions"], roles))}),
              flush=True)
        write()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--which", nargs="+", default=["model", "teacher"])
    p.add_argument("--stages", nargs="+", default=["minima", "scan"], choices=["minima", "scan", "scan0", "keto"])
    p.add_argument("--scan", type=float, nargs=3, default=[-0.8, 0.8, 9], metavar=("D0", "D1", "N"))
    p.add_argument("--points", type=float, nargs="*", default=None, help="scan these d values (overrides --scan)")
    p.add_argument("--scan-steps", type=int, default=200, help="BFGS step limit of one constrained optimization")
    p.add_argument("--point-task", type=int, default=None, help="only the I-th scan point (array task index)")
    p.add_argument("--retry-unconverged", action="store_true", help="redo scan points of --output not converged")
    p.add_argument("--start-from", type=Path, default=None,
                   help="result json whose <--start-engine> geometries start the optimizations (S0 minimum, scan "
                        "points at equal d, keto*); the S1 relaxation always starts from this engine's S0 minimum")
    p.add_argument("--start-engine", default="model")
    p.add_argument("--keto-from-d", type=float, default=None,
                   help="keto*: start from the scan geometry at this d (default: lowest keto-side S1 point, gap > 2 eV)")
    p.add_argument("--no-scan", action="store_true", help="(legacy) same as --stages minima")
    p.add_argument("--geometry", type=Path, default=Path("data/manifests/espt_methyl_salicylate_enol.json"),
                   help="numbers / positions_ang / roles (written by --write-geometry where RDKit is available)")
    p.add_argument("--write-geometry", action="store_true", help="embed the RDKit/MMFF enol conformer and exit")
    p.add_argument("--smiles", default=SMILES, help="ESIPT molecule for --write-geometry (one O-H, one C=O)")
    p.add_argument("--molecule-index", type=Path, default=None,
                   help="index.json of scripts/build_pt_pilot.py: --molecule-task picks the geometry <dir>/<name>.json "
                        "and replaces {name} in --output")
    p.add_argument("--molecule-task", type=int, default=None)
    a = p.parse_args()
    if a.molecule_index is not None:
        name = json.loads(a.molecule_index.read_text())[a.molecule_task]["name"]
        a.geometry = a.molecule_index.parent / f"{name}.json"
        a.output = Path(str(a.output).replace("{name}", name))
    if a.write_geometry:
        numbers, start, roles = enol_geometry(smiles=a.smiles)
        a.geometry.parent.mkdir(parents=True, exist_ok=True)
        a.geometry.write_text(json.dumps(dict(smiles=a.smiles, numbers=numbers, positions_ang=start.tolist(),
                                              roles=roles), indent=1))
        return
    if a.no_scan:
        a.stages = ["minima"]
    # before torch (shared cuSOLVER); the model's reference operators import gpu4pyscf too, and the QM9 modules
    # would otherwise hide it (FOCK_INFERENCE_DISABLE_GPU4PYSCF)
    from gpu4pyscf import dft as _gpu  # noqa: F401
    g = json.loads(a.geometry.read_text())
    numbers, start, roles = g["numbers"], np.asarray(g["positions_ang"]), g["roles"]
    result = dict(smiles=g.get("smiles", SMILES), numbers=numbers, roles=roles)
    if a.output.exists():          # resume
        result.update({k: v for k, v in json.loads(a.output.read_text()).items() if k in ("model", "teacher")})
    a.start_source = None
    if a.start_from is not None:
        src = json.loads(a.start_from.read_text())[a.start_engine]
        a.start_source = {w: src for w in a.which}
    a.output.parent.mkdir(parents=True, exist_ok=True)

    def write():
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(a.output)
    for which in a.which:
        engine = Model(a.checkpoint) if which == "model" else Teacher()
        run_engine(engine, which, numbers, start, roles, result, a, write)
        write()
        del engine


if __name__ == "__main__":
    main()
