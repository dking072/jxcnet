#!/usr/bin/env python3
"""Vertical Delta-SCF (oxidation, reduction, lowest triplet) and broken-symmetry singlets of a TM model checkpoint
against the teacher's UKS transfer labels (scripts/generate_tm_transfer_labels.py: ``<CODE>:uks:ox|red|triplet.npz``,
``<CODE>:bs.npz``), with an attribution of the errors.

Per complex (one geometry context serves every charge and spin state: the learned B97 grid, THC K and J grid depend
on the geometry only, the deformation density carries the charge):
  1. closed-shell RKS SCF of the parent (the linear runtime of scripts/tm_eval_tda.py: learned B97 and THC K, exact
     K0 = 0.2 K[P0], dense one-electron terms, D3(BJ); J exact or the checkpoint's learned J grid), its energy read
     out through the open-shell path (P_a = P_b = P/2) and the frontier orbital energies (Koopmans-type estimates:
     IP ~ -e_HOMO, EA ~ -e_LUMO, compared with the teacher's RKS orbital energies: an operator-only test);
  2. per state, the open-shell runtime (scripts/qm9_cs_open_shell.uks_scf: spin-resolved B3LYP5 B97 on the learned
     grid, per-spin THC exchange, J of the total density) from the parent density (ox / red / triplet: aufbau of the
     parent Fock with the state's (n_alpha, n_beta); bs: the teacher's recipe, RKS HOMO / LUMO mixed by +-45 degrees
     in the two spins);  Delta E = E(state) - E(parent RKS) against the teacher's (vertical: dispersion and E_nn
     cancel), <S^2>;
  3. attribution at the teacher's own densities (parent RKS P_T, state P_a,T / P_b,T): model component energies
     (B97, exchange K0 + learned dK, J, one-electron) minus the teacher's (semilocal, 0.2 x unit exact exchange,
     Coulomb, one-electron).  The model B97 energy is not a training target (tens of mHa off in absolute terms):
     the difference of the B97 error between the state and the parent is the part of the Delta-SCF error that the
     untrained absolute energy fails to cancel; the remainder of the Delta-SCF error (total minus the fixed-density
     component sum) is the density relaxation.

Usage: tm_eval_dscf.py <checkpoint> --free-atoms F.pt --teacher DIR [--teacher DIR] --transfer DIR --output out.json
       [--j exact|learned] [--kinds ox,red,triplet,bs] [--codes A,B] [--max-atoms N] [--shard i/n]
"""
from __future__ import annotations

import os

os.environ.setdefault("MLES_FUNCTIONAL", "b3lyp5")
# The model's runtime settings (scripts/runtime_model.py: free atoms, J grid, pair-RI tables, the TM near-null tau
# 1e-3, no ML-J) are applied by the shared loader; explicit environment variables and the options below win.

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HA_EV = 27.211386245988
KINDS = dict(ox=":uks:ox", red=":uks:red", triplet=":uks:triplet", bs=":bs")
HYB = 0.2      # B3LYP5 exact-exchange fraction (the records' rsh hyb)
MISMATCH_EV = 0.05   # default |relaxation| (eV) above which a state's SCF solution differs from the teacher's
LOOSE_RESIDUAL = 1e-4   # a UKS stalled below this max commutator element still counts in the statistics


def model_parts(fock, ctx, pa, pb):
    """Model energy components (Ha) of spin densities through the open-shell readout."""
    import torch
    energy, _, _ = fock(pa, pb)
    parts = dict(fock.last_parts)
    total = (pa + pb).double()
    k0 = float((ctx.references.v_k0.double() * (total - 0.5 * ctx.p0.double())).sum())
    learned_j = "j_exact" not in parts
    j = (parts["reference"] - k0 + parts["j"]) if learned_j else parts["j_exact"]
    one_electron, constant = parts["one_electron"], parts["constant"]
    if learned_j and getattr(ctx.references, "local", None) is not None:
        # local one-electron runtime: h = T + V_NA with V_NA = V_nuc + V_J0, and the constant carries -(P0|V_J0)/2;
        # move the J0 pieces into J for the teacher-comparable split (one-electron = Tr P (T + V_nuc))
        hcore = getattr(ctx, "_dense_hcore", None)
        if hcore is None:
            hcore = ctx.mol.intor_symmetric("int1e_kin") + ctx.mol.intor_symmetric("int1e_nuc")
            ctx._dense_hcore = hcore = torch.as_tensor(hcore, device=total.device, dtype=torch.float64)
        v_j0 = getattr(ctx, "h_bare", ctx.h).double() - hcore
        one_electron = float((total * hcore).sum())
        j0_constant = -0.5 * float((ctx.p0.double() * v_j0).sum())
        j += float((total * v_j0).sum()) + j0_constant
        constant -= j0_constant
    del torch
    return dict(total=float(energy), b97=parts["b97"], k=k0 + parts["k_learned"], j=j,
                one_electron=one_electron, constant=constant)


def teacher_parts(meta):
    hyb = (meta.get("rsh") or {}).get("hyb", HYB)
    return dict(b97=meta["energy_semilocal_ha"], k=hyb * meta["energy_exact_exchange_unit_ha"],
                j=meta["energy_coulomb_ha"], one_electron=meta["energy_one_electron_ha"])


def errors_mha(model, teacher):
    return {k: 1000 * (model[k] - teacher[k]) for k in teacher}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--free-atoms", type=Path, default=None, help="default: the model's bank (runtime settings)")
    p.add_argument("--teacher", type=Path, action="append", default=[])
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--kinds", default="ox,red,triplet,bs")
    p.add_argument("--codes", default="")
    p.add_argument("--max-atoms", type=int, default=0)
    p.add_argument("--shard", default="")
    p.add_argument("--j", choices=("exact", "learned"), default="exact")
    p.add_argument("--lindep", default="", help="MLES_LINDEP_THRESHOLD: SCF canonical-orthogonalization threshold "
                   "(default auto: full basis below 30 atoms, 1e-4 then 1e-3 above)")
    p.add_argument("--one-electron", choices=("local", "dense"), default="local",
                   help="one-electron + J0 terms: linear-scaling local (the production runtime, default) or dense PySCF "
                        "(comparison mode)")
    p.add_argument("--k0", choices=("exact", "pair_ri"), default="pair_ri",
                   help="K0 = 0.2 K[P0]: integral-free pair-RI tables (default: the model's, or --pair-ri-tables) or exact "
                        "(GPU4PySCF, comparison mode)")
    p.add_argument("--pair-ri-tables", default=os.environ.get("MLES_PAIR_RI_TABLES", ""))
    p.add_argument("--scf-tolerance", type=float, default=1e-6)
    p.add_argument("--uks-tolerance", type=float, default=3e-5)
    p.add_argument("--uks-iterations", type=int, default=200)
    p.add_argument("--no-attribution", action="store_true")
    p.add_argument("--guess", choices=("parent", "teacher"), default="parent",
                   help="parent: the model's own SCF (RKS from P0, states from the parent density); teacher: every SCF "
                        "starts from the teacher's converged density of that state (same solution, operator test)")
    p.add_argument("--mismatch-ev", type=float, default=MISMATCH_EV,
                   help="|relaxation| above this (eV) flags a state whose SCF solution differs from the teacher's")
    p.add_argument("--lindep-mode", choices=("hard", "smooth"), default=None,
                   help="MLES_LINDEP_MODE for lindep auto (default: the runtime's, smooth): parent RKS and UKS states")
    p.add_argument("--smooth-taus", default=None, help="MLES_SMOOTH_TAUS, e.g. 1e-3 (TM default 1e-3; the runtime ladder 1e-4,1e-3 is M1's)")
    p.add_argument("--smooth-profile", choices=("gauss", "step"), default=None,
                   help="MLES_SMOOTH_PROFILE (scripts/smooth_metric.py; default gauss)")
    p.add_argument("--smooth-width", default=None, help="MLES_SMOOTH_WIDTH (step profile, relative)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.free_atoms:
        os.environ["MLES_FREE_ATOMS"] = str(a.free_atoms)
    if a.lindep:
        os.environ["MLES_LINDEP_THRESHOLD"] = a.lindep
    if a.lindep_mode:
        os.environ["MLES_LINDEP_MODE"] = a.lindep_mode
    if a.smooth_taus:
        os.environ["MLES_SMOOTH_TAUS"] = a.smooth_taus
    if a.smooth_profile:
        os.environ["MLES_SMOOTH_PROFILE"] = a.smooth_profile
    if a.smooth_width:
        os.environ["MLES_SMOOTH_WIDTH"] = a.smooth_width
    # a numeric --lindep is the hard cutoff of the parent RKS and of every UKS state alike (before 15 Oct the UKS
    # states kept their own auto 1e-4)
    uks_lindep = float(a.lindep) if a.lindep not in ("", "auto", "none") else None
    if a.k0 == "pair_ri" and a.pair_ri_tables:     # else the model's tables (runtime settings; fit cutoff 14 bohr)
        os.environ["MLES_PAIR_RI_TABLES"] = a.pair_ri_tables
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:
        pass
    import torch
    from scripts.qm9_cs_open_shell import UnrestrictedFock, uks_scf
    from scripts.qm9_cs_runtime import GeometryContext, bare_one_electron, lindep_mode, lindep_telemetry
    from scripts.tm_eval_tda import load_model, metal_of
    device = torch.device("cuda")
    state, model, options = load_model(a.checkpoint, a.j, device)
    kinds = [k for k in a.kinds.split(",") if k]
    # parents: every code with at least one state label
    found = {}
    for kind in kinds:
        for path in a.transfer.glob(f"*{KINDS[kind]}.npz"):
            code = path.name[: -len(f"{KINDS[kind]}.npz")]
            found.setdefault(code, {})[kind] = path
    if a.codes:
        found = {c: v for c, v in found.items() if c in set(a.codes.split(","))}
    sized = []
    for code, labels in found.items():
        meta = json.loads(str(np.load(next(iter(labels.values())))["meta"]))
        if a.max_atoms and int(meta["natoms"]) > a.max_atoms:
            continue
        sized.append((int(meta["natoms"]), code))
    sized.sort()
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        sized = sized[i::n]
    rows = json.loads(a.output.read_text())["rows"] if a.output.exists() else []
    rows = [r for r in rows if "error" not in r]       # failed complexes are retried on resume
    done = {r["code"] for r in rows}
    header = dict(checkpoint=str(a.checkpoint), step=state.get("step"), j=a.j, k0=a.k0, one_electron=a.one_electron,
                  lindep=os.environ.get("MLES_LINDEP_THRESHOLD", "auto"), lindep_mode=lindep_mode(),
                  smooth_taus=os.environ.get("MLES_SMOOTH_TAUS", "1e-4,1e-3"), smooth_profile=os.environ.get("MLES_SMOOTH_PROFILE", "gauss"), guess=a.guess,
                  j_grid=os.environ.get("MLES_J_GRID") if a.j == "learned" else None)
    for natoms, code in sized:
        if code in done:
            continue
        labels = found[code]
        parent_path = next((d / f"{code}.npz" for d in a.teacher if (d / f"{code}.npz").exists()), None)
        if parent_path is None and (a.transfer / f"{code}:rks.npz").exists():
            parent_path = a.transfer / f"{code}:rks.npz"     # special-set parents (e.g. the Cu(I) complexes)
        first = np.load(next(iter(labels.values())))
        if parent_path is not None:
            parent = np.load(parent_path)
            pmeta = json.loads(str(parent["meta"]))
            numbers, positions = parent["numbers"], np.asarray(parent["positions_ang"])
            if not np.allclose(positions, np.asarray(first["positions_ang"]), atol=1e-6):
                raise ValueError(f"{code}: transfer geometry differs from the teacher record")
        else:
            parent, pmeta = None, None
            numbers, positions = first["numbers"], np.asarray(first["positions_ang"])
        if pmeta is not None:
            charge0 = int(pmeta["charge"])
        else:      # the parent charge from a label: triplet / bs share it, ox is +1, red is -1
            kind = next(k for k in ("triplet", "bs", "ox", "red") if k in labels)
            shift = dict(triplet=0, bs=0, ox=1, red=-1)[kind]
            charge0 = int(json.loads(str(np.load(labels[kind])["meta"]))["charge"]) - shift
        tick = time.perf_counter()
        row = dict(code=code, metal=metal_of(numbers), natoms=natoms, charge=charge0, j=a.j, states={})
        ctx = st = fock = None
        try:
            ctx = GeometryContext(model, numbers, positions, charge=charge0, one_electron=a.one_electron, k0_mode=a.k0,
                                  j_mode=a.j)
            start = None
            if a.guess == "teacher" and parent is not None:
                c0 = torch.as_tensor(np.asarray(parent["mo_coeff_occ"]), device=device, dtype=torch.float64)
                start = 2.0 * c0 @ c0.mT
            st = ctx.scf(tolerance=a.scf_tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"),
                         guess=start)
            fock = UnrestrictedFock(ctx)
            pdens = st.density.double()
            parent_model = model_parts(fock, ctx, 0.5 * pdens, 0.5 * pdens)
            nelec0 = int(sum(int(z) for z in numbers)) - charge0
            nocc = nelec0 // 2
            eps = st.energies.double().cpu().numpy()
            row["rks"] = dict(energy_ha=parent_model["total"], homo_ev=float(eps[nocc - 1]) * HA_EV,
                              lumo_ev=float(eps[nocc]) * HA_EV, scf_builds=int(ctx.timings.get("fock_builds", 0)),
                              lindep_removed=int(ctx.timings.get("lindep_removed", 0)), lindep=lindep_telemetry(ctx))
            if pmeta is not None:
                teacher_e0 = float(pmeta["energy_total_ha"]) + float(pmeta.get("energy_dispersion_ha") or 0.0)
                te = np.sort(np.asarray(parent["mo_energy"], dtype=np.float64).ravel())
                row["rks"].update(energy_error_mha=1000 * (parent_model["total"] - teacher_e0),
                                  teacher_homo_ev=float(te[nocc - 1]) * HA_EV,
                                  teacher_lumo_ev=float(te[nocc]) * HA_EV)
                row["rks"]["homo_error_ev"] = row["rks"]["homo_ev"] - row["rks"]["teacher_homo_ev"]
                row["rks"]["lumo_error_ev"] = row["rks"]["lumo_ev"] - row["rks"]["teacher_lumo_ev"]
                if not a.no_attribution:
                    c = torch.as_tensor(np.asarray(parent["mo_coeff_occ"]), device=device, dtype=torch.float64)
                    pt = c @ c.mT
                    with bare_one_electron(ctx):     # the functional at the teacher density (no SCF-frame penalty)
                        parent_at_teacher = model_parts(fock, ctx, pt, pt)
                    row["rks"]["fixed_density_errors_mha"] = errors_mha(parent_at_teacher, teacher_parts(pmeta))
            c_rks = st.coefficients.double()
        except Exception as error:   # noqa: BLE001
            row["error"] = f"parent: {type(error).__name__}: {str(error)[:300]}"
            rows.append(row)
            print(json.dumps(row), flush=True)
            ctx = st = fock = None           # a failed parent must not keep its context alive into the next complex
            import gc
            gc.collect()
            from scripts.tm_eval_tda import release_pair_ri_compositions
            release_pair_ri_compositions()
            continue
        for kind, path in labels.items():
            t = np.load(path)
            meta = json.loads(str(t["meta"]))
            out = dict(teacher_converged=bool(meta.get("converged")), charge=int(meta["charge"]),
                       spin=int(meta["spin"]))
            if not meta.get("converged"):
                row["states"][kind] = out
                continue
            tock = time.perf_counter()
            try:
                nelec = int(sum(int(z) for z in numbers)) - int(meta["charge"])
                twos = int(meta["spin"])
                na, nb = (nelec + twos) // 2, (nelec - twos) // 2
                if kind == "bs":
                    occ = c_rks[:, :nocc].clone()
                    h, lumo = c_rks[:, nocc - 1], c_rks[:, nocc]
                    ca, cb = occ.clone(), occ.clone()
                    ca[:, -1] = (h + lumo) / np.sqrt(2)
                    cb[:, -1] = (h - lumo) / np.sqrt(2)
                    guess = (ca @ ca.mT, cb @ cb.mT)
                else:
                    guess = (0.5 * pdens, 0.5 * pdens)
                if a.guess == "teacher" and "mo_coeff_occ_alpha" in t.files:
                    ca_g = torch.as_tensor(np.asarray(t["mo_coeff_occ_alpha"]), device=device, dtype=torch.float64)
                    cb_g = torch.as_tensor(np.asarray(t["mo_coeff_occ_beta"]), device=device, dtype=torch.float64)
                    guess = (ca_g @ ca_g.mT, cb_g @ cb_g.mT)
                ust = uks_scf(ctx, na, nb, guess=guess, tolerance=a.uks_tolerance,
                              maximum_iterations=a.uks_iterations, lindep_threshold=uks_lindep)
                pa, pb = ust.densities
                s_mat = ctx.overlap.double()
                sz = 0.5 * (na - nb)
                s2 = sz * (sz + 1) + nb - float((pa @ s_mat @ pb @ s_mat).trace())
                parent_total = parent_model["total"]
                if (getattr(ctx, "smooth", None) is not None
                        and ust.lindep.get("smooth_tau") != row["rks"].get("lindep", {}).get("smooth_tau")):
                    # the state's SCF moved up the tau ladder: the parent energy with the same penalty lambda(S)
                    parent_total = model_parts(fock, ctx, 0.5 * pdens, 0.5 * pdens)["total"]
                    out["parent_retau"] = ust.lindep.get("smooth_tau")
                de_model = (ust.energy - parent_total) * HA_EV
                if kind == "bs":
                    de_teacher = float(meta["bs_minus_rks_ev"])
                elif pmeta is not None:
                    de_teacher = (float(meta["energy_total_ha"]) - float(pmeta["energy_total_ha"])) * HA_EV
                else:
                    de_teacher = None
                out.update(converged=bool(ust.converged), iterations=int(ust.iterations), residual=float(ust.residual),
                           s2=s2, teacher_s2=meta.get("s2"), delta_ev=de_model, teacher_delta_ev=de_teacher,
                           energy_ha=float(ust.energy),
                           broken=bool((pa - pb).abs().max() > 1e-3) if kind == "bs" else None,
                           teacher_broken=meta.get("broken"), lindep=dict(ust.lindep))
                if de_teacher is not None:
                    out["delta_error_ev"] = de_model - de_teacher
                if pmeta is not None:
                    teacher_e = float(meta["energy_total_ha"]) + float(meta.get("energy_dispersion_ha") or 0.0)
                    out["energy_error_mha"] = 1000 * (float(ust.energy) - teacher_e)
                if not a.no_attribution and "mo_coeff_occ_alpha" in t.files and pmeta is not None:
                    ca_t = torch.as_tensor(np.asarray(t["mo_coeff_occ_alpha"]), device=device, dtype=torch.float64)
                    cb_t = torch.as_tensor(np.asarray(t["mo_coeff_occ_beta"]), device=device, dtype=torch.float64)
                    with bare_one_electron(ctx):
                        state_at_teacher = model_parts(fock, ctx, ca_t @ ca_t.mT, cb_t @ cb_t.mT)
                    err = errors_mha(state_at_teacher, teacher_parts(meta))
                    out["fixed_density_errors_mha"] = err
                    base = row["rks"].get("fixed_density_errors_mha")
                    if base is not None:
                        delta = {k: (err[k] - base[k]) * HA_EV / 1000 for k in err}
                        out["fixed_density_delta_ev"] = delta
                        if "delta_error_ev" in out and kind != "bs":
                            out["relaxation_ev"] = out["delta_error_ev"] - sum(delta.values())
                            out["state_mismatch"] = bool(abs(out["relaxation_ev"]) > a.mismatch_ev)
            except Exception as error:   # noqa: BLE001
                out["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            out["seconds"] = round(time.perf_counter() - tock, 1)
            row["states"][kind] = out
        row["seconds"] = round(time.perf_counter() - tick, 1)
        row["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        rows.append(row)
        print(json.dumps(row), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
        from scripts.tm_eval_tda import release_pair_ri_compositions
        ctx = st = fock = None
        release_pair_ri_compositions()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    summary = summarize(rows)
    print(json.dumps(summary), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(**header, rows=rows, summary=summary), indent=1))


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if not len(v):
        return None
    return dict(n=int(len(v)), mae=float(np.abs(v).mean()), rmse=float(np.sqrt((v ** 2).mean())),
                max=float(np.abs(v).max()), mse=float(v.mean()))


def summarize(rows):
    out = {}
    ok = [r for r in rows if "rks" in r]
    out["rks_homo_ev"] = stats([r["rks"].get("homo_error_ev") for r in ok])
    out["rks_lumo_ev"] = stats([r["rks"].get("lumo_error_ev") for r in ok])
    out["rks_energy_mha"] = stats([r["rks"].get("energy_error_mha") for r in ok])
    for kind in KINDS:
        states = [r["states"][kind] for r in ok if kind in r.get("states", {})]
        # converged, or stalled just above the UKS tolerance (max commutator element < LOOSE_RESIDUAL)
        good = [s for s in states if "delta_error_ev" in s and (s.get("converged") or
                                                                 (s.get("residual") or 1.0) < LOOSE_RESIDUAL)]
        stalled = sum(1 for s in good if not s.get("converged"))
        if kind == "bs":   # the teacher's broken-symmetry SCF fell back to the RKS solution: not a reference
            collapsed = [s for s in good if s.get("teacher_broken") is False and s.get("broken")]
            for s in collapsed:
                s["state_mismatch"] = True
        if not states:
            continue
        for s in good:     # rows written before the flag existed: derive it from the stored relaxation
            if "state_mismatch" not in s and s.get("relaxation_ev") is not None:
                s["state_mismatch"] = bool(abs(s["relaxation_ev"]) > MISMATCH_EV)
        matched = [s for s in good if not s.get("state_mismatch")]
        entry = dict(labels=len(states), converged=len(good),
                     failed=sum(1 for s in states if "error" in s or s.get("converged") is False),
                     mismatched=sum(1 for s in good if s.get("state_mismatch")), stalled_included=stalled,
                     delta_ev=stats([s["delta_error_ev"] for s in good]),
                     delta_matched_ev=stats([s["delta_error_ev"] for s in matched]),
                     energy_mha=stats([s.get("energy_error_mha") for s in good]))
        if good and "fixed_density_delta_ev" in good[0]:
            for comp in good[0]["fixed_density_delta_ev"]:
                entry[f"fixed_density_{comp}_ev"] = stats([s["fixed_density_delta_ev"][comp] for s in good
                                                           if "fixed_density_delta_ev" in s])
            entry["relaxation_ev"] = stats([s.get("relaxation_ev") for s in good])
        if kind == "ox":    # Koopmans: IP ~ -e_HOMO, error = -(homo error)
            entry["koopmans_ev"] = stats([-r["rks"].get("homo_error_ev") for r in ok if kind in r["states"]
                                          and r["rks"].get("homo_error_ev") is not None])
        if kind == "red":
            entry["koopmans_ev"] = stats([-r["rks"].get("lumo_error_ev") for r in ok if kind in r["states"]
                                          and r["rks"].get("lumo_error_ev") is not None])
        out[kind] = entry
    return out


if __name__ == "__main__":
    main()
