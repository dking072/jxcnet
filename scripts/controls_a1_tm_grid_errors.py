#!/usr/bin/env python3
"""Control A1 for the transition-metal model (M3): the error of each learned quadrature -- the B97 grid, the THC
exchange (K) chart and the cell-J grid -- against its exact component at the teacher density, against standard grids
and the same architecture untrained, on the 50 validation complexes of the tmQM split (the ones with a reference bank).

Per complex, component and grid (all at the teacher density of the wave-1 record, B3LYP5/def2-TZVP):
  energy error   component energy at P_teacher minus the exact component energy (mHa);
  force error    fixed-density component force against the label's (meV/A, RMS over atoms);
  Fock blocks    RMS of the component operator error in the teacher MO basis (OO / OV / low VV, mHa).
References (the training targets, scripts/train_tm_cs.TMRecords): B97 = the semilocal part of B3LYP5 on the teacher's
level-4 grid with grid response (label v_semilocal_ao, grad_semilocal_fixed_p); K = exact 0.2 K of P - P0; J = exact
Hartree of P - P0 (reference bank).  The model rows use the trainer's validation evaluation (train_tm_cs
.component_errors, bounded, tile-local FP32 B97), so the trained rows equal the trainer's teacher-density validation.

Families:
  trained           the checkpoint (B97 grid, K chart, J grid);
  cold              the same architecture untrained: zero CDF heads (the model's radial rule and Lebedev placement
                    inside its partition) at several Lebedev orders (B97, J) and chart sizes (K);
  standard          GPU4PySCF B3LYP5 semilocal on PySCF Treutler-Becke + Lebedev grids (unpruned) and NWChem-pruned
                    levels (B97, with grid response); the cell J of the model on the same points held fixed in space
                    (J; the weight derivative is omitted, so its force is a lower bound).
There is no excitation column: the validation records carry no TDA amplitudes.

Usage: controls_a1_tm_grid_errors.py CKPT --teacher DIR [--teacher DIR] --bank DIR --free-atoms F.pt
       [--codes A,B | --limit N --offset M] [--components b97 k j] [--families trained cold standard] --output rows.jsonl
       controls_a1_tm_grid_errors.py summarize rows.jsonl [...] [--compositions comp.json] [--json out.json]
The summary pools the force RMSE over atoms and reports the raw energy error (mean, SD) and the energy error after one
offset per element fitted over the complexes, as a leave-one-out RMS (the in-sample residual of 19 element offsets on 50
complexes understates it; a complex whose fit cannot leave it out -- the only one with its element -- is dropped from
that RMS).  Element counts come from the rows ("composition") or from --compositions {code: {Z: count}}.  Repeated
(complex, component, family, grid) rows keep the first file's row.
"""
from __future__ import annotations

import os

os.environ.setdefault("MLES_FUNCTIONAL", "b3lyp5")
os.environ.setdefault("TM_BECKE_DTYPE", "float32")      # the training run's --becke-dtype float32

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

try:
    from gpu4pyscf import dft as _gpu  # noqa: F401   (before torch: shared cuSOLVER)
except ImportError:
    pass
import numpy as np  # noqa: E402
import torch  # noqa: E402

BOHR = 0.529177210903
HA_MEV = 27211.386245988
MEV_ANG = HA_MEV / BOHR
STANDARD = [   # (heavy radial, H radial, Lebedev order), Treutler-Becke, unpruned
    (15, 8, 26), (20, 10, 38), (25, 12, 50), (30, 15, 74), (40, 20, 110), (50, 25, 194), (75, 40, 302)]
NWCHEM_LEVELS = [0, 1, 2, 3]
COLD_ANGULAR = [26, 50, 86, 146, 194, 302]      # B97 / J: the model's radial rule at these Lebedev orders
COLD_K = [(3, 26), (4, 38), (6, 50), (8, 74), (10, 110)]


# ------------------------------------------------------------------------------------------------ teacher side
class Semilocal:
    """B3LYP5 semilocal piece with GPU4PySCF at the teacher density, as scripts/generate_tm_teacher_labels.py."""

    def __init__(self, record):
        import cupy as cp
        from scripts.train_tm_cs import build_mol
        self.cp = cp
        t = record["teacher"]
        self.mol = build_mol(np.asarray(t["numbers"]), np.asarray(t["positions_ang"]), record["charge"])
        self.dm = np.asarray(t["p_alpha"]) + np.asarray(t["p_beta"])

    def grid(self, *, atom_grid=None, level=None):
        from gpu4pyscf import dft
        mf = dft.RKS(self.mol, xc="b3lyp5")
        mf.verbose = 0
        if atom_grid is not None:
            mf.grids.atom_grid = {self.mol.atom_symbol(i): (atom_grid[1] if self.mol.atom_symbol(i) == "H"
                                                            else atom_grid[0], atom_grid[2])
                                  for i in range(self.mol.natm)}
            mf.grids.prune = None
        else:
            mf.grids.level = level
        mf.grids.build()
        return mf

    def evaluate(self, mf):
        """(points, energy, operator, force) of the semilocal piece on mf.grids (grid response + 2 vxc1.P)."""
        from gpu4pyscf.grad.rks import get_exc_full_response
        cp = self.cp
        dm = cp.asarray(self.dm)
        _, exc, vxc = mf._numint.nr_rks(self.mol, mf.grids, "b3lyp5", dm)
        g, extra = get_exc_full_response(mf._numint, self.mol, mf.grids, "b3lyp5", dm)
        gradient = np.asarray(cp.asnumpy(cp.asarray(g))) + 2.0 * np.asarray(cp.asnumpy(cp.asarray(extra)))
        out = dict(points=int(len(mf.grids.weights)), energy=float(exc), operator=np.asarray(cp.asnumpy(vxc)),
                   force=-gradient, coords=cp.asnumpy(cp.asarray(mf.grids.coords)),
                   weights=cp.asnumpy(cp.asarray(mf.grids.weights)))
        cp.get_default_memory_pool().free_all_blocks()
        return out


# ------------------------------------------------------------------------------------------------ model side
def load(checkpoint, device):
    """The TM model of a checkpoint with its own J grid."""
    from scripts.train_tm_cs import attach_j_grid_master, build_model
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = SimpleNamespace(**{**dict(element_shells=None, k_identity=True), **state["args"]})
    model = build_model(args, device)
    model.load_state_dict(state["model"])
    plan = (state.get("j_grid") or {}).get("shell_plan")
    attach_j_grid_master(model, plan, state["j_master"])
    model.trunk.eval()
    return model, state, args, plan


def cold_model(args, plan, device, **overrides):
    """The architecture at initialization (zero CDF heads; T = I) with some size arguments replaced."""
    from scripts.train_tm_cs import attach_j_grid_master, build_model
    model = build_model(SimpleNamespace(**{**vars(args), **overrides}), device)
    attach_j_grid_master(model, plan, None)
    model.trunk.eval()
    return model


def model_rows(model, record, components, device, b97_local):
    """train_tm_cs.component_errors at the teacher density, plus the point counts."""
    from scripts.train_tm_cs import component_errors
    errs = component_errors(model, record, components, training=False, device=device, bounded=True,
                            b97_local=b97_local)
    out = {}
    for name in components:
        e = errs[name]
        out[name] = {k: float(e[k].double().square().mean().sqrt()) for k in ("oo_mha", "ov_mha", "vv_mha",
                                                                            "force_mev_per_ang")}
        out[name]["energy_mha"] = float(e["energy_mha"])
    return out


def j_fixed_points(model, record, coords_bohr, weights, device):
    """The model's cell J (AO charge mode) on a standard point set held fixed in space: energy, operator, force."""
    from model.integrals.one_electron import overlap_of_positions
    from scripts.tm_bounded import bounded_cell_energy, bounded_features, bounded_j_grid
    from scripts.train_tm_cs import j_cell
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    r = tensor(np.asarray(t["positions_ang"]) / BOHR).requires_grad_(True)
    p = tensor(np.asarray(t["p_alpha"]) + np.asarray(t["p_beta"])).requires_grad_(True)
    owner = torch.as_tensor(record["owner"], dtype=torch.long, device=device)
    with torch.no_grad():
        template = bounded_j_grid(model, model.j_grid_master, record["row"], r.detach(),
                                  bounded_features(model, record["row"], r.detach()))
    cell = j_cell()
    base = float(model.config["width_scale"]) * cell.width_scale
    prepared = SimpleNamespace(grid=template.grid, positions=r, coordinates=tensor(coords_bohr)[None],
                               grid_weights=tensor(weights)[None], width_base=base)
    with torch.enable_grad():
        live_s = overlap_of_positions(r[None], tensor(t["overlap"])[None], tensor(record["ip"])[None], owner,
                                      len(record["row"]["numbers"]))[0]
        energy = bounded_cell_energy(cell, base, prepared, p - tensor(record["p0"]), live_s, "ao")
        op, grad = torch.autograd.grad(energy, (p, r))
    return float(energy), 0.5 * (op + op.mT), grad


def errors_vs_target(record, name, energy, operator, force, device):
    """Errors of an (energy, AO operator, force) against the component's training target, as component_errors."""
    from scripts.qm9_cs_contract import teacher_errors
    from scripts.train_tm_cs import ENERGY_KEY
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    target_operator, target_force = record["target"]["b97_full" if name == "b97" else name]
    e = teacher_errors(tensor(operator) - tensor(target_operator), tensor(force) - tensor(target_force), t,
                       record["ip"], record["owner"])
    out = {k: float(e[k].double().square().mean().sqrt()) for k in ("oo_mha", "ov_mha", "vv_mha", "force_mev_per_ang")}
    out["energy_mha"] = 1000.0 * (energy - record["energies"][ENERGY_KEY[name]])
    return out


# ------------------------------------------------------------------------------------------------ summary
def offset_energy_errors(energy, compositions):
    """Per-element offsets fitted by least squares: in-sample residual RMS and leave-one-out RMS (hat-matrix form,
    complexes with leverage 1 dropped), with the number of complexes in the latter."""
    elements = sorted({z for c in compositions for z in c})
    x = np.array([[c.get(z, 0) for z in elements] for c in compositions], float)
    coef, *_ = np.linalg.lstsq(x, energy, rcond=None)
    residual = energy - x @ coef
    leverage = np.einsum("ij,ji->i", x, np.linalg.pinv(x))
    keep = leverage < 1.0 - 1e-6
    loo = residual[keep] / (1.0 - leverage[keep])
    return float(np.sqrt((residual ** 2).mean())), float(np.sqrt((loo ** 2).mean())), int(keep.sum())


def summarize(paths, out_json=None, compositions=None):
    rows = [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    comp = {k: {str(z): n for z, n in v.items()} for k, v in json.loads(Path(compositions).read_text()).items()} \
        if compositions else {}
    comp.update({r["id"]: r["composition"] for r in rows if "composition" in r})
    groups, seen = defaultdict(list), set()
    for r in rows:
        key = (r["id"], r["component"], r["family"], r["grid"])
        if key not in seen:
            seen.add(key)
            groups[key[1:]].append(r)
    out = []
    for (component, family, grid), rs in sorted(groups.items()):
        w = np.array([3 * r["atoms"] for r in rs], float)
        force = float(np.sqrt((w * np.array([r["force_mev_per_ang"] for r in rs]) ** 2).sum() / w.sum()))
        energy = np.array([r["energy_mha"] for r in rs])
        s = dict(component=component, family=family, grid=grid, complexes=len(rs),
                 points_per_atom=float(np.mean([r["points_per_atom"] for r in rs])),
                 force_rmse_mev_per_ang=force,
                 ov_rms_mha=float(np.sqrt(np.mean([r["ov_mha"] ** 2 for r in rs]))),
                 oo_rms_mha=float(np.sqrt(np.mean([r["oo_mha"] ** 2 for r in rs]))),
                 energy_mean_mha=float(energy.mean()), energy_sd_mha=float(energy.std()),
                 energy_rms_mha=float(np.sqrt((energy ** 2).mean())))
        if all(r["id"] in comp for r in rs):
            fit, loo, n = offset_energy_errors(energy, [comp[r["id"]] for r in rs])
            s.update(energy_offset_fit_rms_mha=fit, energy_offset_loo_rms_mha=loo, energy_offset_loo_complexes=n)
        out.append(s)
    for s in out:
        print(f"{s['component']:4s} {s['family']:24s} {s['grid']:12s} n {s['complexes']:3d} pts/atom "
              f"{s['points_per_atom']:8.0f} force {s['force_rmse_mev_per_ang']:8.2f} OV {s['ov_rms_mha']:.3f} "
              f"energy {s['energy_mean_mha']:+8.2f} ± {s['energy_sd_mha']:.2f} mHa"
              + (f", offsets LOO {s['energy_offset_loo_rms_mha']:.2f}" if "energy_offset_loo_rms_mha" in s else ""))
    if out_json:
        Path(out_json).write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("rows", nargs="+")
        p.add_argument("--json", default=None)
        p.add_argument("--compositions", default=None)
        a = p.parse_args()
        summarize(a.rows, a.json, a.compositions)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--teacher", type=Path, action="append", required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--free-atoms", type=Path, required=True)
    p.add_argument("--codes", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--components", nargs="+", default=["b97", "k", "j"])
    p.add_argument("--families", nargs="+", default=["trained", "cold", "standard"])
    p.add_argument("--cold-angular", nargs="+", type=int, default=None, help="B97 / J untrained Lebedev orders")
    p.add_argument("--cold-k", nargs="+", default=None, metavar="SHELLSxLEBEDEV", help="untrained K chart sizes")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from scripts.train_tm_cs import TMRecords
    device = torch.device("cuda")
    model, state, args, plan = load(a.checkpoint, device)
    records = TMRecords(a.teacher, a.bank, a.free_atoms)
    codes = a.codes.split(",") if a.codes else list(state["validation"])
    codes = codes[a.offset:a.offset + a.limit] if a.limit else codes[a.offset:]
    b97_local = dict(ao_threshold=None, ao_dtype=torch.float32)       # the training run's --b97-local float32
    cold_angular = COLD_ANGULAR if a.cold_angular is None else a.cold_angular
    cold_k = COLD_K if a.cold_k is None else [tuple(int(v) for v in x.lower().split("x")) for x in a.cold_k]
    colds = {}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.output.exists():
        done = {json.loads(line)["id"] for line in a.output.read_text().splitlines() if line.strip()}
    for code in codes:
        if code in done:
            continue
        tick = time.perf_counter()
        record = records.load(code)
        natm = int(record["natoms"])
        numbers = [int(z) for z in record["row"]["numbers"]]
        base_row = dict(id=code, metal=record["metal"], atoms=natm, nao=int(record["nao"]),
                        composition={str(z): numbers.count(z) for z in sorted(set(numbers))})
        out = []

        def emit(component, family, label, points, fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                values = fn()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                out.append(dict(base_row, component=component, family=family, grid=label, error="oom"))
                return
            except Exception as error:  # noqa: BLE001  (one grid failing must not lose the complex)
                out.append(dict(base_row, component=component, family=family, grid=label,
                                error=f"{type(error).__name__}: {error}"[:200]))
                return
            torch.cuda.synchronize()
            out.append(dict(base_row, component=component, family=family, grid=label, points_per_atom=points / natm,
                            **values, seconds=round(time.perf_counter() - start, 2),
                            peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)))

        # standard grids first, while PyTorch holds no GPU memory (GPU4PySCF allocates through CuPy); the J rows on
        # their points are evaluated after the model rows
        torch.cuda.empty_cache()
        standard = []
        if "standard" in a.families and ("b97" in a.components or "j" in a.components):
            import cupy as cp
            sl = Semilocal(record)
            specs = [("treutler_lebedev", f"{s_[0]}/{s_[1]}x{s_[2]}", dict(atom_grid=s_)) for s_ in STANDARD]
            specs += [("nwchem_pruned", f"level{lv}", dict(level=lv)) for lv in NWCHEM_LEVELS + [4]]
            for family, label, spec in specs:
                try:
                    ev = sl.evaluate(sl.grid(**spec))
                except Exception as error:  # noqa: BLE001
                    out.append(dict(base_row, component="b97", family=family, grid=label,
                                    error=f"{type(error).__name__}: {error}"[:200]))
                    cp.get_default_memory_pool().free_all_blocks()
                    continue
                if "b97" in a.components:
                    emit("b97", family, label, ev["points"],
                         lambda ev=ev: errors_vs_target(record, "b97", ev["energy"], ev["operator"], ev["force"],
                                                        device))
                standard.append((family, label, ev["points"], ev["coords"], ev["weights"]))
                cp.get_default_memory_pool().free_all_blocks()
            del sl
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        # the model's point counts: the B97 rule (the J grid uses it too) and the K chart
        from scripts.tm_bounded import bounded_features, bounded_j_grid
        r0 = torch.as_tensor(np.asarray(record["teacher"]["positions_ang"]) / BOHR, device=device)

        def b97_points(m):
            with torch.no_grad():
                g = bounded_j_grid(m, m.j_grid_master, record["row"], r0, bounded_features(m, record["row"], r0))
            return int(g.coordinates.shape[1])
        n_b97 = b97_points(model)
        n_k = int(args.k_shells) * int(args.k_angular) * natm

        def emit_group(family, label_of, points_of, m, comps):
            """One component_errors call for several components of a model; an OOM marks all of them."""
            try:
                vals = model_rows(m, record, comps, device, b97_local)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for name in comps:
                    out.append(dict(base_row, component=name, family=family, grid=label_of(name), error="oom"))
                return
            for name in comps:
                emit(name, family, label_of(name), points_of(name), lambda n=name: vals[n])

        if "trained" in a.families:
            emit_group("trained", lambda n: "trained", lambda n: n_k if n == "k" else n_b97, model, a.components)
        if "cold" in a.families:
            for ang in cold_angular:
                key = ("b97", ang)
                if key not in colds:
                    colds[key] = cold_model(args, plan, device, b97_angular=ang)
                m = colds[key]
                comps = [c for c in a.components if c in ("b97", "j")]
                if comps:
                    npts = b97_points(m)
                    emit_group("cold", lambda n, ang=ang: f"model rule x{ang}", lambda n, npts=npts: npts, m, comps)
            if "k" in a.components:
                for shells, ang in cold_k:
                    key = ("k", shells, ang)
                    if key not in colds:
                        colds[key] = cold_model(args, plan, device, k_shells=shells, k_angular=ang)
                    m = colds[key]
                    emit("k", "cold", f"{shells}x{ang}", shells * ang * natm,
                         lambda m=m: model_rows(m, record, ["k"], device, b97_local)["k"])
        if "j" in a.components:
            for family, label, points, coords, weights in standard:
                if points / natm > 15000:
                    continue

                def j_row(coords=coords, weights=weights):
                    e, op, g = j_fixed_points(model, record, coords, weights, device)
                    return errors_vs_target(record, "j", e, op.detach().double().cpu().numpy(),
                                            -g.detach().double().cpu().numpy(), device)
                emit("j", family + "_fixed_points", label, points, j_row)
                torch.cuda.empty_cache()
        with a.output.open("a") as fh:
            for row in out:
                fh.write(json.dumps(row) + "\n")
        brief = {f"{r['component']}:{r['family']}:{r['grid']}": (round(r.get("points_per_atom", 0)),
                                                                 round(r.get("force_mev_per_ang", -1), 1),
                                                                 round(r.get("energy_mha", 0), 2))
                 if "error" not in r else r["error"][:40] for r in out}
        print(json.dumps(dict(id=code, atoms=natm, seconds=round(time.perf_counter() - tick, 1), rows=brief)),
              flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
