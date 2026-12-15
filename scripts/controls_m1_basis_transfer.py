#!/usr/bin/env python3
"""Basis-set transfer of the organic model: the trained grids, unchanged, in AO basis sets other than def2-SVPD.

The networks read atomic numbers and positions only, so the point sets of a geometry do not depend on the AO basis.
What depends on it is everything evaluated on them (densities, the overlap fit of the exchange weights) and the
free-atom references.  This control runs one checkpoint in several basis sets and compares each run with a teacher
of the same functional in the same basis:

  teacher   GPU4PySCF wB97X-D/<basis>, grid level 4, SCF 1e-10: orbitals, electronic gradient, five singlet TDA roots
            (the settings of scripts/generate_qm9_tda_force_reference.py)
  model     the checkpoint with model.basis = <basis>; free-atom densities of that basis
            (scripts/generate_fhi_aims_free_atoms.py, the recipe of the def2-SVPD bank); the free-atom exchange K0 by
            exact integrals in every basis (the pair tables of the runtime exist for def2-SVPD only), so the
            comparison isolates the learned terms.  ``--k0 pair_ri`` runs the tabulated K0 (def2-SVPD)
  terms     the operator error of each learned term at the teacher's density P: the semilocal operator on the learned
            grid against GPU4PySCF's on a level-4 grid, the Gaussian-cell Coulomb operator of P - P0 against the exact
            J[P - P0], the chart exchange operator against the exact range-weighted K[P - P0]; blocks in the teacher's
            MO basis, as the Fock blocks of the model stage.  Also the residual of the overlap fit of the exchange
            chart (no labels): how well the chart points, with weights refitted in this basis, reproduce S
  summary   the error measures of test-suite/00_qm9_test100 per basis

The error definitions are those of scripts/check_qm9_cs_linear_runtime.py (Fock blocks in the teacher's MO basis at
the model's SCF density, HOMO / LUMO, S0 force) and scripts/compare_qm9_excited_forces.py (roots matched by energy
order; a root is near-degenerate when a neighbouring teacher root lies within 0.1 eV).  The teacher's total force is
its electronic gradient plus the functional's dispersion force (geometry-only: model/hybrid/chg_dispersion.py, the
term the runtime adds too; checked against the def2-SVPD bank record when ``--bank`` is given).

Usage:
    python -m scripts.controls_m1_basis_transfer teacher --basis def2-tzvp --geometries <test-100 JSON> \
        --molecules 25 --output teacher_def2tzvp
    python -m scripts.controls_m1_basis_transfer model $M1_CKPT --basis def2-tzvp --teacher teacher_def2tzvp \
        --free-atoms free_atoms_hcnof_def2tzvp_wb97xd_r2048.pt [--bank <def2-SVPD bank records>] \
        --output model_def2tzvp.json
    python -m scripts.controls_m1_basis_transfer summary model_*.json --output basis_transfer_m1.json
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
HA_TO_MEV_PER_ANG = 1000 * HA_EV / BOHR_ANG
TRAINING_BASIS = "def2-svpd"


def select(ids, molecules, start=0):
    """``molecules`` ids spread evenly over the sorted list (0: all)."""
    ids = sorted(ids)[start:]
    if not molecules or molecules >= len(ids):
        return ids
    return [ids[i] for i in np.linspace(0, len(ids) - 1, molecules).round().astype(int)]


def _host(value):
    return np.asarray(value.get() if hasattr(value, "get") else value)


def teacher(a):
    import cupy as cp
    from gpu4pyscf import dft
    from pyscf import gto
    a.output.mkdir(parents=True, exist_ok=True)
    rows = json.loads(a.geometries.read_text())
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    for cid in select(rows, a.molecules):
        out = a.output / f"{cid}.npz"
        if out.exists():
            continue
        row = rows[cid]
        mol = gto.M(atom=[(int(z), tuple(x)) for z, x in zip(row["numbers"], row["positions_ang"])],
                    unit="Angstrom", basis=a.basis, verbose=0)
        timing = {}

        def timed(name, fn):
            cp.cuda.Device().synchronize()
            tick = time.perf_counter()
            value = fn()
            cp.cuda.Device().synchronize()
            timing[name] = time.perf_counter() - tick
            return value
        mf = dft.RKS(mol, xc="wb97xd")
        mf.grids.level = a.grid_level
        mf.conv_tol = 1e-10
        timed("scf_seconds", mf.kernel)
        gradient = _host(timed("ground_gradient_seconds", lambda: mf.nuc_grad_method().kernel()))
        td = mf.TDA()
        td.nstates = a.roots
        timed("tda_seconds", td.kernel)
        density = _host(mf.make_rdm1())
        overlap = mol.intor_symmetric("int1e_ovlp")
        np.savez(out, numbers=np.asarray(row["numbers"]), positions_ang=np.asarray(row["positions_ang"]),
                 mo_coeff=_host(mf.mo_coeff), mo_energy=_host(mf.mo_energy), mo_occ=_host(mf.mo_occ),
                 p_alpha=0.5 * density, p_beta=0.5 * density, energy_scf_ha=float(mf.e_tot),
                 ground_gradient_ha_per_bohr=gradient, roots_ha=_host(td.e),
                 scf_converged=bool(mf.converged), tda_converged=_host(td.converged),
                 overlap_min_eigenvalue=float(np.linalg.eigvalsh(overlap)[0]))
        meta = dict(config_id=cid, basis=a.basis, atoms=mol.natm, nao=int(mol.nao_nr()), device=device,
                    grid_level=a.grid_level, **timing)
        (a.output / f"{cid}.meta.json").write_text(json.dumps(meta))
        print(json.dumps(dict(meta, roots_ev=(_host(td.e) * HA_EV).tolist())), flush=True)


def set_basis(model, basis):
    """The AO basis of a loaded model: the composition templates (B97 / J grid, exchange chart) are rebuilt in it.
    The grid networks and their weights are untouched."""
    model.basis = str(basis)
    for source in (model.b97_source, model.k_source, model.k_chart):
        source.basis = str(basis)
        source.cache.clear()
    model.clones.clear()
    model._j_clones.clear()


def model_stage(a):
    os.environ["MLES_FREE_ATOMS"] = str(a.free_atoms)
    os.environ["MLES_K0_MODE"] = a.k0
    from gpu4pyscf import dft as _gpu  # noqa: F401  (GPU authority before torch)
    import torch
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.check_qm9_cs_linear_runtime import configure, evaluate
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA
    from model.hybrid.d3bj_dispersion import dispersion
    model = load_model(a.checkpoint)
    options = configure(model, "linear")
    set_basis(model, a.basis)
    rows = []
    paths = sorted(a.teacher.glob("*.npz"))
    for path in (paths[:a.molecules] if a.molecules else paths):
        cid = path.stem
        t = dict(np.load(path))
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        numbers, positions = np.asarray(t["numbers"]), np.asarray(t["positions_ang"])
        # total teacher force (Ha/A): electronic gradient in this basis + the functional's dispersion (geometry-only)
        dispersion_force = -dispersion(numbers, positions / BOHR_ANG).gradient_ha_per_bohr / BOHR_ANG
        t["forces_ha_per_ang"] = -t["ground_gradient_ha_per_bohr"] / BOHR_ANG + dispersion_force
        bank = np.load(a.bank / f"{cid}.npz") if a.bank is not None else None
        if bank is not None:
            if np.abs(positions - bank["positions_ang"]).max() > 1e-8:
                raise ValueError(f"{cid}: the teacher geometry differs from the bank record")
            if np.abs(dispersion_force - bank["forces_dispersion_chg_ha_per_ang"]).max() > 1e-8:
                raise ValueError(f"{cid}: the dispersion force differs from the bank record")
        row = dict(config_id=cid, atoms=int(len(numbers)), basis=a.basis, nao=int(meta["nao"]), k0=a.k0,
                   overlap_min_eigenvalue=float(t["overlap_min_eigenvalue"]),
                   teacher_seconds={k: v for k, v in meta.items() if k.endswith("_seconds")})
        if a.basis == TRAINING_BASIS and bank is not None:
            # the teacher of this control against the bank the model was trained and tested on
            row["teacher_vs_bank"] = dict(
                mo_energy_max_ev=float(np.abs(t["mo_energy"] - bank["mo_energy"]).max() * HA_EV),
                electronic_force_rms_mev_per_ang=float(np.sqrt(np.mean(
                    (-t["ground_gradient_ha_per_bohr"] / BOHR_ANG - bank["forces_electronic_ha_per_ang"]) ** 2))
                    * 1000 * HA_EV))
        try:
            ground, _ = evaluate(model, "linear", numbers, positions, t, with_forces=True)
            row["ground"] = {k: v for k, v in ground.items() if k not in ("timings_ms", "held_gib", "peak_gib")}
            row["ground"]["seconds"] = {k: ground[k] for k in ("context_s", "scf_s", "forces_s") if k in ground}
            torch.cuda.empty_cache()
            ctx = GeometryContext(model, numbers, positions, k0_mode=a.k0, one_electron=options["one_electron"])
            tolerance = 1e-7
            try:
                scf = ctx.scf(tolerance=tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"))
            except ValueError:   # FP32 K/J floor: the production residual
                tolerance = 5e-7
                scf = ctx.scf(tolerance=tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"))
            tda = QM9TDA(ctx, scf)
            solved = tda.solve(roots=a.roots, tolerance=1e-5, maximum_subspace=160)
            model_roots = solved.eigenvalues.double().cpu().numpy() * HA_EV
            teacher_roots = np.asarray(t["roots_ha"]) * HA_EV
            near = [bool(min(abs(teacher_roots[i] - teacher_roots[j]) for j in (i - 1, i + 1)
                             if 0 <= j < len(teacher_roots)) < a.degeneracy_ev) for i in range(len(teacher_roots))]
            row["excited"] = dict(scf_tolerance=tolerance, model_roots_ev=model_roots.tolist(),
                                  teacher_roots_ev=teacher_roots.tolist(), near_degenerate=near,
                                  tda_converged=bool(np.all(t["tda_converged"])))
            del ctx, scf, tda, solved
        except (ValueError, RuntimeError, torch.OutOfMemoryError) as error:
            row["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
        torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row), flush=True)
        a.output.write_text(json.dumps(dict(basis=a.basis, checkpoint=str(a.checkpoint), k0=a.k0,
                                            free_atoms=str(a.free_atoms), rows=rows), indent=1))


def terms_stage(a):
    os.environ["MLES_FREE_ATOMS"] = str(a.free_atoms)
    os.environ["MLES_K0_MODE"] = "exact"
    from gpu4pyscf import dft
    import torch
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.check_qm9_cs_linear_runtime import configure
    from scripts.qm9_cold_scf_authority import RANGES
    from scripts.qm9_cs_runtime import GeometryContext
    model = load_model(a.checkpoint)
    options = configure(model, "linear")
    if model.b97_mode != "full":
        raise NotImplementedError("the term comparison assumes the full semilocal integrand on the learned grid")
    set_basis(model, a.basis)
    rows = []
    chosen = select([path.stem for path in a.teacher.glob("*.npz")], a.molecules)
    for path in (a.teacher / f"{cid}.npz" for cid in chosen):
        t = np.load(path)
        numbers, positions = np.asarray(t["numbers"]), np.asarray(t["positions_ang"])
        ctx = GeometryContext(model, numbers, positions, k0_mode="exact", one_electron=options["one_electron"])
        mol = ctx.mol
        p_np = np.asarray(t["p_alpha"]) + np.asarray(t["p_beta"])
        p = torch.as_tensor(p_np, device=ctx.device, dtype=torch.float64)
        delta = p - ctx.p0
        delta_np = delta.cpu().numpy()
        with torch.no_grad():
            v_xc = ctx.b97(p)[1].double()
            v_j = ctx.fused(p)[1].double() - v_xc            # the Gaussian-cell J of P - P0 on the learned J grid
            v_k = ctx.k._single_operator_energy((0.5 * delta).float(), operator=True)[1].double()
        mf = ctx.references._mf
        ks = dft.RKS(mol, xc="wb97xd")
        ks.grids.level = a.grid_level
        ks.grids.build()
        exact = dict(
            xc=_host(ks._numint.nr_rks(mol, ks.grids, "wb97xd", p_np)[2]),
            j=_host(mf.get_j(mol, delta_np)),
            k=-0.5 * sum(c * _host(mf.get_k(mol, delta_np, omega=(w if w else None))) for w, c in RANGES))
        learned = dict(xc=v_xc, j=v_j, k=v_k)
        c = np.asarray(t["mo_coeff"])
        occ = np.asarray(t["mo_occ"]) > 1.5
        row = dict(config_id=path.stem, atoms=int(len(numbers)), basis=a.basis, nao=int(mol.nao_nr()), terms={},
                   chart=_chart_overlap(ctx))
        total = 0.0
        for name in ("xc", "j", "k"):
            value = learned[name].cpu().numpy()
            dev = c.T @ (0.5 * (value + value.T) - exact[name]) @ c * 1000
            total = total + dev
            row["terms"][name] = _blocks(dev, occ)
        row["terms"]["sum"] = _blocks(total, occ)
        rows.append(row)
        print(json.dumps(row), flush=True)
        a.output.write_text(json.dumps(dict(basis=a.basis, checkpoint=str(a.checkpoint), stage="terms", rows=rows),
                                       indent=1))
        del ctx
        torch.cuda.empty_cache()


def _chart_overlap(ctx):
    """Residual of the overlap fit S ~ sum_p a_p c_p c_p^T of the exchange chart of a geometry (the label-free term
    of the training loss, ColdComponentBoundary.k_overlap_residual, on the tapered chart the runtime contracts):
    RMS element of X^T (fit - S) X with X = S^-1/2, i.e. the error in the orthonormality of any orthonormal orbital
    set of the basis, and the relative Frobenius error of the fitted overlap in the AO basis."""
    import torch
    k = ctx.k
    natm, points, width = k.chart.shape
    nao = k.topology.nao
    dense = k.chart.new_zeros(natm, points, nao + 1)                      # pad columns (index nao) dropped
    dense.scatter_(2, k.topology.loc6[:, None, :].expand(natm, points, width), k.chart)
    dense = dense[..., :nao].reshape(natm * points, nao).double()
    overlap = torch.as_tensor(ctx.mol.intor("int1e_ovlp"), device=dense.device, dtype=torch.float64)
    values, vectors = torch.linalg.eigh(overlap)
    x = (vectors * values.clamp_min(1.0e-6).rsqrt()) @ vectors.mT
    error = dense.mT @ (dense * k.dual.reshape(-1, 1).double()) - overlap
    return dict(points=int(natm * points), orthonormality_rms=float((x.mT @ error @ x).square().mean().sqrt()),
                overlap_relative_error=float(error.norm() / overlap.norm()))


def _blocks(dev, occ):
    """RMS of the OV / OO / lowest-26 VV blocks of an operator difference in the MO basis (mHa)."""
    rms = lambda m: float(np.sqrt(np.mean(m ** 2)))        # noqa: E731
    return dict(ov_mha=rms(dev[np.ix_(occ, ~occ)]), oo_mha=rms(dev[np.ix_(occ, occ)]),
                low_vv_mha=rms(dev[np.ix_(~occ, ~occ)][:26, :26]))


def summarize(rows):
    """The measures of test-suite/00_qm9_test100 over the rows of one basis."""
    done = [r for r in rows if "error" not in r]
    ground = [r["ground"] for r in done]
    out: dict = dict(molecules=len(done), failures=[dict(config_id=r["config_id"], error=r["error"])
                                               for r in rows if "error" in r])
    if not done:
        return out
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))      # noqa: E731
    out.update(
        nao_mean=float(np.mean([r["nao"] for r in done])),
        s0_force_rmse_mev_per_ang=float(np.sqrt(sum(g["force_sq_sum"] for g in ground)
                                                / sum(g["force_count"] for g in ground))),
        # RMS over molecules of the per-molecule block RMS, as the test-100 table
        ov_mha=rms([g["ov_mha"] for g in ground]),
        oo_mha=rms([g["oo_mha"] for g in ground]),
        low_vv_mha=rms([g["low_vv_mha"] for g in ground]),
        homo_error_mean_ev=float(np.mean([g["homo_error_ev"] for g in ground])),
        lumo_error_mean_ev=float(np.mean([g["lumo_error_ev"] for g in ground])),
        homo_error_rms_ev=rms([g["homo_error_ev"] for g in ground]),
        lumo_error_rms_ev=rms([g["lumo_error_ev"] for g in ground]),
        gap_error_mean_ev=float(np.mean([g["lumo_error_ev"] - g["homo_error_ev"] for g in ground])),
        gap_error_rms_ev=rms([g["lumo_error_ev"] - g["homo_error_ev"] for g in ground]),
        dipole_error_mean_debye=float(np.mean([g["dipole_error_debye"] for g in ground])))
    s1, s1_clean, roots_all, roots_clean = [], [], [], []
    for r in done:
        e = r["excited"]
        error = np.asarray(e["model_roots_ev"]) - np.asarray(e["teacher_roots_ev"])
        s1.append(error[0])
        if not e["near_degenerate"][0]:
            s1_clean.append(error[0])
        roots_all += error.tolist()
        roots_clean += [x for x, near in zip(error, e["near_degenerate"]) if not near]
    out.update(s1_root_rms_ev=rms(s1), s1_root_mean_ev=float(np.mean(s1)),
               s1_nondegenerate=dict(states=len(s1_clean), root_rms_ev=rms(s1_clean)),
               roots_rms_ev=rms(roots_all), roots_max_abs_ev=float(np.max(np.abs(roots_all))),
               roots_nondegenerate=dict(states=len(roots_clean), root_rms_ev=rms(roots_clean),
                                        root_mean_ev=float(np.mean(roots_clean))))
    return out


def summary(a):
    result = dict(description="Organic model (one checkpoint, unchanged) run in several AO basis sets against a "
                              "wB97X-D teacher in the same basis; scripts/controls_m1_basis_transfer.py",
                  training_basis=TRAINING_BASIS, runs={})
    for path in a.rows:
        data = json.loads(path.read_text())
        if data.get("stage") == "terms":
            rms = lambda v: float(np.sqrt(np.mean(np.square(v))))      # noqa: E731
            out = dict(molecules=len(data["rows"]), config_ids=[r["config_id"] for r in data["rows"]])
            for name in ("xc", "j", "k", "sum"):
                out[name] = {b: rms([r["terms"][name][b] for r in data["rows"]])
                             for b in ("ov_mha", "oo_mha", "low_vv_mha")}
            if all("chart" in r for r in data["rows"]):
                out["chart"] = {name: float(np.mean([r["chart"][name] for r in data["rows"]]))
                                for name in ("orthonormality_rms", "overlap_relative_error")}
            result.setdefault("terms", {})[data["basis"]] = out
            print(f"{data['basis']:12s} terms n={out['molecules']:3d}  OV/OO/VV (mHa)  " + "  ".join(
                f"{name} {out[name]['ov_mha']:.3f}/{out[name]['oo_mha']:.3f}/{out[name]['low_vv_mha']:.3f}"
                for name in ("xc", "j", "k", "sum")) + (
                f"  chart overlap {out['chart']['overlap_relative_error']:.4f}" if "chart" in out else ""))
            continue
        key = data["basis"] + ("" if data["k0"] == "exact" else f" ({data['k0']} K0)")
        result["runs"][key] = dict(basis=data["basis"], k0=data["k0"], **summarize(data["rows"]),
                                   config_ids=[r["config_id"] for r in data["rows"]])
        s = result["runs"][key]
        print(f"{key:24s} n={s['molecules']:3d}  S0 force {s['s0_force_rmse_mev_per_ang']:6.2f} meV/A  "
              f"OV/OO/VV {s['ov_mha']:.3f}/{s['oo_mha']:.3f}/{s['low_vv_mha']:.3f} mHa  "
              f"HOMO/LUMO {s['homo_error_mean_ev']:+.3f}/{s['lumo_error_mean_ev']:+.3f} eV  "
              f"gap rms {s['gap_error_rms_ev']:.3f}  S1 rms {s['s1_root_rms_ev']:.4f}  "
              f"roots rms {s['roots_nondegenerate']['root_rms_ev']:.4f} eV "
              f"({s['roots_nondegenerate']['states']})")
    a.output.write_text(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    t = sub.add_parser("teacher")
    t.add_argument("--basis", required=True)
    t.add_argument("--geometries", type=Path, required=True, help="JSON {config_id: {numbers, positions_ang}}")
    t.add_argument("--molecules", type=int, default=0, help="this many, spread evenly over the sorted ids (0: all)")
    t.add_argument("--roots", type=int, default=5)
    t.add_argument("--grid-level", type=int, default=4)
    t.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("model")
    m.add_argument("checkpoint")
    m.add_argument("--basis", required=True)
    m.add_argument("--teacher", type=Path, required=True, help="directory of the teacher stage")
    m.add_argument("--free-atoms", type=Path, required=True, help="free-atom bank of this basis")
    m.add_argument("--bank", type=Path, help="def2-SVPD bank records (checks of the teacher and the dispersion force)")
    m.add_argument("--k0", default="exact", choices=("exact", "pair_ri"))
    m.add_argument("--molecules", type=int, default=0)
    m.add_argument("--roots", type=int, default=5)
    m.add_argument("--degeneracy-ev", type=float, default=0.1)
    m.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("terms")
    c.add_argument("checkpoint")
    c.add_argument("--basis", required=True)
    c.add_argument("--teacher", type=Path, required=True)
    c.add_argument("--free-atoms", type=Path, required=True)
    c.add_argument("--molecules", type=int, default=0, help="this many of the teacher's molecules, evenly spread (0: all)")
    c.add_argument("--grid-level", type=int, default=4)
    c.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("rows", type=Path, nargs="+")
    s.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    dict(teacher=teacher, model=model_stage, terms=terms_stage, summary=summary)[a.stage](a)


if __name__ == "__main__":
    main()
