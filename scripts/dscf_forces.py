#!/usr/bin/env python3
"""Forces of Delta-SCF (charged / open-shell) states: the ML models against their teachers (paper Fig. 2b).

Model forces are the analytic UKS forces of the runtime (scripts/qm9_cs_open_shell.uks_forces) at the converged
uks_scf state; finite differences of the UKS energy serve only as a correctness check of the analytic gradient on
a few small species (central differences at steps h and 2h, Richardson-combined: the FP32 parts of the energy carry
~1e-7 Ha of noise, which a 1e-3 A step turns into several meV/A).  Dispersion is left out on both sides (the
model's dispersion is the teacher's): electronic forces only.

Subcommands
  gmtkn-teacher MANIFEST --output T.jsonl --dm-dir D
      GMTKN55 G21IP/G21EA/DIPCS10 H/C/N/O/F species (scripts/build_gmtkn55_ipea_manifest.py), multi-atom only: CPU
      PySCF wB97X-D/def2-SVPD, grid level 4, the stability procedure of scripts/gmtkn55_ipea_teacher.run (RKS for
      closed shells, UKS for open shells), analytic electronic gradient with grid response; spin densities to D.
  gmtkn-model CKPT MANIFEST --teacher T.jsonl --dm-dir D --output M.jsonl [--fd ID,...] [--closed-check ID,...]
      M1 on the production runtime (scripts/runtime_model.py): UKS from the teacher's converged densities (same
      state), analytic UKS forces against the teacher's gradient; --fd: full finite-difference check of the analytic
      force; --closed-check: closed-shell runtime forces (qm9_cs_runtime.forces) against uks_forces at the same
      density (closed-shell limit).
  tm-model CKPT --transfer LABELS --output M.jsonl [--codes ...] [--shard i/n] [--fd CODE:KIND,...]
           [--fd-directions K] [--closed-check CODE,...]
      M3: the vertical Delta-SCF states of the held-out tmQM complexes (transfer labels <CODE>:uks:{ox,red,triplet}.npz:
      teacher B3LYP5/def2-TZVP UKS from GPU4PySCF, grid-response gradients, grad_total_ha_per_bohr = electronic) from
      the teacher's converged state (tm_eval_dscf --guess teacher), at the neutral geometry, context of the parent
      charge (as tm_eval_dscf); analytic forces of every state.  --fd: FD check (all 3N components, or K random unit
      directions with --fd-directions K); --closed-check: the parent's closed-shell limit.
  check CKPT GEOMS --id ID [--charge Q] [--unpaired U] [--fd-directions K] --output C.jsonl
      Any geometry (scripts/uvvis_oscillators.read_geometries formats): closed-shell limit of the neutral molecule and
      a directional FD check of the (Q, U) state, e.g. a >= 30-atom M1 molecule on the smooth near-null metric.
  summarize --gmtkn M.jsonl --tm M.jsonl --output-dir DIR
      gmtkn55_forces.json / tmqm_forces.json: per-structure rows and pooled RMSE per category.
Errors: model - teacher force, meV/A; RMSE over Cartesian components.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
HA_EV = 27.211386245988
MEV_ANG = 1000 * HA_EV          # Ha/A -> meV/A
TM_KINDS = dict(ox=":uks:ox", red=":uks:red", triplet=":uks:triplet")


# ------------------------------------------------------------------------------------------------ GMTKN55 teacher
def gmtkn_teacher(a):
    from pyscf import dft, gto
    manifest = json.loads(Path(a.manifest).read_text())
    species = sorted(((k, v) for k, v in manifest["species"].items() if len(v["symbols"]) > 1),
                     key=lambda kv: (len(kv[1]["symbols"]), kv[0]))
    if a.only:
        species = [(k, v) for k, v in species if k in set(a.only.split(","))]
    out, dm_dir = Path(a.output), Path(a.dm_dir)
    dm_dir.mkdir(parents=True, exist_ok=True)
    done = {json.loads(ln)["id"] for ln in out.read_text().splitlines() if ln.strip()} if out.exists() else set()
    with out.open("a") as fh:
        for key, sp in species:
            if key in done:
                continue
            tick = time.perf_counter()
            row = dict(id=key, subset=sp["subset"], natoms=len(sp["symbols"]), charge=sp["charge"],
                       unpaired=sp["unpaired"])
            try:
                mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(sp["symbols"], sp["positions_ang"])], unit="Angstrom",
                            basis="def2-svpd", charge=sp["charge"], spin=sp["unpaired"], verbose=0)
                closed = sp["unpaired"] == 0
                mf = (dft.RKS if closed else dft.UKS)(mol, xc="wb97xd")
                mf.grids.level = 4
                mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-6, 200
                mf.kernel()
                notes = []
                if not mf.converged:
                    mf = mf.newton()
                    mf.kernel()
                    notes.append("second-order rerun")
                stable = None
                for attempt in range(3):          # scripts/gmtkn55_ipea_teacher.run
                    try:
                        if closed:
                            mo_i, _, stable_i, stable_e = mf.stability(internal=True, external=True,
                                                                       return_status=True)
                            stable = dict(internal=bool(stable_i), rks_to_uks=bool(stable_e))
                        else:
                            mo_i, _, stable_i, _ = mf.stability(internal=True, external=False, return_status=True)
                            stable = dict(internal=bool(stable_i))
                        if stable_i:
                            break
                        notes.append(f"internal instability, re-optimized ({attempt + 1})")
                        mf.kernel(dm0=mf.make_rdm1(mo_i, mf.mo_occ))
                    except Exception as error:   # noqa: BLE001
                        notes.append("stability check failed: " + repr(error)[:120])
                        break
                g = mf.nuc_grad_method()
                g.grid_response = True
                grad = np.asarray(g.kernel())
                dm = np.asarray(mf.make_rdm1())
                pa, pb = (0.5 * dm, 0.5 * dm) if dm.ndim == 2 else (dm[0], dm[1])
                np.savez(dm_dir / (key.replace("/", "__") + ".npz"), alpha=pa, beta=pb, grad_ha_bohr=grad)
                row.update(energy_ha=float(mf.e_tot), converged=bool(mf.converged), stable=stable, notes=notes,
                           s2=0.0 if closed else float(mf.spin_square()[0]), method="RKS" if closed else "UKS",
                           nao=int(mol.nao), grad_ha_bohr=grad.tolist())
            except Exception as error:   # noqa: BLE001
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            row["seconds"] = round(time.perf_counter() - tick, 1)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "grad_ha_bohr"}), flush=True)


# ------------------------------------------------------------------------------------------------ QM9 teacher
QM9_KINDS = dict(cation=(1, 1), anion=(-1, 1), triplet=(0, 2))       # kind: (charge, unpaired)


def qm9_teacher(a):
    """Vertical Delta-SCF states of the QM9 test molecules (Fig. 2b set) at the neutral geometry: GPU4PySCF UKS
    wB97X-D/def2-SVPD, grid level 4 (the test suite's QM9 teacher, scripts/generate_qm9_tda_force_reference), no
    dispersion (electronic energy and gradient, as gmtkn-teacher), analytic gradient with grid response.  Writes a
    gmtkn-model manifest (species <id>/<kind>) next to the teacher rows, so gmtkn-model runs the model side."""
    import cupy as cp
    from gpu4pyscf import dft as gdft
    from pyscf import gto
    from pyscf.data.elements import _symbol
    geoms = json.loads(Path(a.geometries).read_text())
    kinds = [k for k in a.kinds.split(",") if k]
    species = {}
    for cid, g in geoms.items():
        for kind in kinds:
            charge, unpaired = QM9_KINDS[kind]
            species[f"{cid}/{kind}"] = dict(subset=f"QM9 {kind}", symbols=[_symbol(int(z)) for z in g["numbers"]],
                                            numbers=[int(z) for z in g["numbers"]], positions_ang=g["positions_ang"],
                                            charge=charge, unpaired=unpaired)
    Path(a.manifest_out).write_text(json.dumps(dict(note="QM9 test-100 vertical Delta-SCF states (neutral geometry)",
                                                    species=species), indent=1))
    keys = sorted(species, key=lambda k: (len(species[k]["symbols"]), k))
    if a.only:
        keys = [k for k in keys if k.split("/")[0] in set(a.only.split(","))]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        keys = keys[i::n]
    out, dm_dir = Path(a.output), Path(a.dm_dir)
    dm_dir.mkdir(parents=True, exist_ok=True)
    done = {json.loads(ln)["id"] for ln in out.read_text().splitlines() if ln.strip()} if out.exists() else set()
    with out.open("a") as fh:
        for key in keys:
            if key in done:
                continue
            sp = species[key]
            tick = time.perf_counter()
            row = dict(id=key, subset=sp["subset"], natoms=len(sp["symbols"]), charge=sp["charge"],
                       unpaired=sp["unpaired"])
            try:
                mol = gto.M(atom=[(s_, tuple(p_)) for s_, p_ in zip(sp["symbols"], sp["positions_ang"])],
                            unit="Angstrom", basis="def2-svpd", charge=sp["charge"], spin=sp["unpaired"], verbose=0)
                mf = gdft.UKS(mol, xc="wb97xd")
                mf.grids.level = 4
                mf.conv_tol, mf.max_cycle = 1e-10, 200
                if getattr(mf, "disp", None):
                    raise ValueError(f"dispersion attached to the SCF ({mf.disp}); expected electronic only")
                mf.kernel()
                notes = []
                if not mf.converged:
                    mf = mf.newton()
                    mf.kernel()
                    notes.append("second-order rerun")
                g = mf.nuc_grad_method()
                g.grid_response = True
                gk = g.kernel()
                grad = np.asarray(gk.get() if hasattr(gk, "get") else gk)
                dm = cp.asnumpy(mf.make_rdm1())
                np.savez(dm_dir / (key.replace("/", "__") + ".npz"), alpha=dm[0], beta=dm[1], grad_ha_bohr=grad)
                occ, eps = (cp.asnumpy(x) for x in (mf.mo_occ, mf.mo_energy))
                row.update(energy_ha=float(mf.e_tot), converged=bool(mf.converged), notes=notes,
                           s2=float(mf.spin_square()[0]), method="UKS (GPU4PySCF)", nao=int(mol.nao),
                           homo_ha=float(max(eps[s][occ[s] > 0.5].max() for s in (0, 1) if (occ[s] > 0.5).any())),
                           lumo_ha=float(min(eps[s][occ[s] < 0.5].min() for s in (0, 1))),
                           grad_ha_bohr=grad.tolist())
                del mf, g
                cp.get_default_memory_pool().free_all_blocks()
            except Exception as error:   # noqa: BLE001
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            row["seconds"] = round(time.perf_counter() - tick, 1)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "grad_ha_bohr"}), flush=True)


# ------------------------------------------------------------------------------------------------ model side
def _runtime(checkpoint, j_mode="learned"):
    try:
        import gpu4pyscf.dft  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:
        pass
    from scripts.runtime_model import prepare_runtime
    prepare_runtime(checkpoint, j_mode=j_mode)
    from scripts.runtime_model import context_options, load_runtime_model
    model, settings, options = load_runtime_model(checkpoint, j_mode=j_mode)
    return model, settings, options, dict(context_options(settings, options), j_mode=j_mode)


class Engine:
    """UKS states, electronic energies and analytic electronic forces at (displaced) geometries of one structure."""

    def __init__(self, model, options, ctx_kwargs, numbers, positions, charge, spin, *, tolerance, energy_tolerance,
                 iterations, lindep=None, fixed_count=False, fp64_scf=False):
        """``lindep``: an explicit hard overlap cutoff for every UKS SCF (checks; default the runtime's);
        ``fixed_count``: displaced SCFs of the FD check remove the reference's number of overlap directions (the
        cutoff placed between that eigenvalue and the next), so a hard cutoff does not jump."""
        self.model, self.options, self.kw = model, options, ctx_kwargs
        self.lindep, self.fixed_count, self.fp64_scf = lindep, fixed_count, fp64_scf
        self.numbers, self.positions = list(map(int, numbers)), np.asarray(positions, float)
        self.charge, self.spin = int(charge), spin
        self.scf = dict(tolerance=tolerance, energy_tolerance=energy_tolerance, maximum_iterations=iterations)
        self.contexts = 0

    def context(self, positions=None):
        from scripts.qm9_cs_runtime import GeometryContext
        self.contexts += 1
        pos = self.positions if positions is None else positions
        return GeometryContext(self.model, self.numbers, pos, charge=self.charge, spin=self.spin, **self.kw)

    def solve(self, ctx, nalpha, nbeta, guess, remove=None, precise=False):
        """UKS state; ``remove``: hard cutoff removing exactly this many overlap directions; ``precise``: also the
        FP64 energy readout of the converged densities (finite-difference checks)."""
        import torch
        from scripts.qm9_cs_open_shell import UnrestrictedFock, uks_scf
        from scripts.qm9_cs_runtime import ctx_dispersion
        threshold = self.lindep
        if remove is not None:
            s_eig = torch.linalg.eigvalsh(ctx.overlap.double())
            threshold = float(0.5 * (s_eig[remove - 1] + s_eig[remove])) if remove > 0 else float(0.5 * s_eig[0])
        st = uks_scf(ctx, nalpha, nbeta, guess=guess, lindep_threshold=threshold, precise=self.fp64_scf, **self.scf)
        pa, pb = st.densities
        s_mat = ctx.overlap.double()
        sz = 0.5 * (nalpha - nbeta)
        s2 = sz * (sz + 1) + nbeta - float((pa @ s_mat @ pb @ s_mat).trace())
        disp = float(ctx_dispersion(ctx).energy_ha)
        precise_energy = None
        if precise:
            precise_energy = float(UnrestrictedFock(ctx, precise=True)(pa, pb)[0]) - disp
        return dict(state=st, energy=float(st.energy) - disp, energy_precise=precise_energy,
                    densities=(pa.detach().clone(), pb.detach().clone()),
                    converged=bool(st.converged), residual=float(st.residual), iterations=int(st.iterations), s2=s2,
                    nalpha=nalpha, nbeta=nbeta, lindep_removed=int(st.lindep.get("lindep_removed", 0) or 0),
                    lindep=str(st.lindep.get("lindep_threshold")))

    @staticmethod
    def gradient(ctx, state=None, densities=None):
        """Electronic dE/dR (Ha/A, [N, 3]) of the analytic UKS force (dispersion removed)."""
        from scripts.qm9_cs_open_shell import uks_forces
        total, dispersion = uks_forces(ctx, state, densities=densities)
        return -(total - dispersion).double().cpu().numpy() / BOHR_ANG


def _check(ref, val, s2_tol=0.02):
    bad = []
    if not val["converged"] and val["residual"] > 1e-5:
        bad.append(f"unconverged {val['residual']:.1e}")
    if abs(val["s2"] - ref["s2"]) > s2_tol:
        bad.append(f"s2 {ref['s2']:.3f}->{val['s2']:.3f}")
    if val["lindep_removed"] != ref["lindep_removed"]:
        bad.append(f"lindep {ref['lindep_removed']}->{val['lindep_removed']}")
    return bad


def fd_gradient(engine, ref, directions, h):
    """Richardson-combined central differences of the state's electronic energy (FP64 readout of the converged
    densities) along unit directions (A):
    D = (4 D(h) - D(2h)) / 3, O(h^4); [dE/du (Ha/A)], the h-only values, and problems (state flips etc.)."""
    import torch
    out, plain, problems = [], [], []
    for j, u in enumerate(directions):
        e = {}
        for step in (h, -h, 2 * h, -2 * h):
            ctx = engine.context(engine.positions + step * u.reshape(-1, 3))
            val = engine.solve(ctx, ref["nalpha"], ref["nbeta"], ref["densities"],
                               remove=ref["lindep_removed"] if engine.fixed_count else None, precise=True)
            bad = _check(ref, val)
            if bad:
                problems.append(dict(direction=j, step=step, problems=bad))
            e[step] = val["energy_precise"]
            del ctx, val
        d1 = (e[h] - e[-h]) / (2 * h)
        d2 = (e[2 * h] - e[-2 * h]) / (4 * h)
        out.append((4 * d1 - d2) / 3)
        plain.append(d1)
        torch.cuda.empty_cache()
    return np.asarray(out), np.asarray(plain), problems


def _directions(n3, k, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((k, n3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _seed(name):
    return int.from_bytes(name.encode(), "little") % (2 ** 32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fd_report(engine, ref, analytic, directions, h):
    """FD check of an analytic gradient [N, 3] (Ha/A) along the directions: meV/A differences."""
    fd, plain, problems = fd_gradient(engine, ref, directions, h)
    proj = directions @ analytic.ravel()
    d = (fd - proj) * MEV_ANG
    return dict(fd_step_ang=h, fd_directions=len(directions), fd_minus_analytic_rms_mev_ang=_rms(d),
                fd_minus_analytic_max_mev_ang=float(np.abs(d).max()),
                fd_h_only_minus_analytic_rms_mev_ang=_rms((plain - proj) * MEV_ANG),
                fd_projected_force_rms_mev_ang=_rms(proj * MEV_ANG), fd_problems=problems)


def closed_shell_limit(engine, ctx):
    """Closed-shell runtime forces (qm9_cs_runtime.forces) against uks_forces at the same density (P/2, P/2), and
    against uks_forces of a UKS SCF (n_a = n_b) started there: meV/A (total forces, dispersion included)."""
    from scripts.qm9_cs_open_shell import uks_forces
    from scripts.qm9_cs_runtime import forces
    st = ctx.scf(tolerance=1e-8, solver=engine.options["solver"], lindep_threshold=engine.options.get("lindep"))
    f_cs, _, _ = forces(ctx, st.density, st.fock, retained_occupied=getattr(st, "retained_occupied", None))
    f_cs = f_cs.double().cpu().numpy()
    half = 0.5 * st.density.double()
    f_u, _ = uks_forces(ctx, None, densities=(half, half))
    f_u = f_u.double().cpu().numpy()
    fock = st.fock.double()
    f_c, _ = uks_forces(ctx, None, densities=(half, half), focks=(fock, fock))
    f_c = f_c.double().cpu().numpy()
    n = ctx.mol.nelectron // 2
    val = engine.solve(ctx, n, n, (half, half))
    f_s, _ = uks_forces(ctx, val["state"])
    f_s = f_s.double().cpu().numpy()
    au = MEV_ANG / BOHR_ANG                                                   # Ha/bohr -> meV/A
    return dict(closed_uks_same_density_rms_mev_ang=_rms((f_u - f_cs) * au),
                closed_uks_same_density_max_mev_ang=float(np.abs(f_u - f_cs).max() * au),
                closed_uks_scf_rms_mev_ang=_rms((f_s - f_cs) * au),
                closed_uks_same_density_closed_fock_max_mev_ang=float(np.abs(f_c - f_cs).max() * au),
                closed_force_rms_mev_ang=_rms(f_cs * au), closed_lindep=str(ctx.timings.get("lindep_threshold")),
                closed_smooth_tau=ctx.timings.get("smooth_tau"), uks_residual=val["residual"],
                uks_energy_minus_closed_mha=1000 * (val["state"].energy - float(st.energy))
                if getattr(st, "energy", None) is not None else None)


# ------------------------------------------------------------------------------------------------ GMTKN55 model
def gmtkn_model(a):
    import torch
    model, settings, options, kw = _runtime(a.checkpoint)
    manifest = json.loads(Path(a.manifest).read_text())
    teacher = {r["id"]: r for r in map(json.loads, Path(a.teacher).read_text().splitlines()) if "error" not in r}
    keys = sorted(teacher, key=lambda k: (teacher[k]["natoms"], k))
    fd = set(filter(None, a.fd.split(",")))
    closed = set(filter(None, a.closed_check.split(",")))
    if a.only or fd or closed:
        keys = [k for k in keys if k in set(filter(None, a.only.split(","))) | fd | closed]
    out = Path(a.output)
    done = {json.loads(ln)["id"] for ln in out.read_text().splitlines() if ln.strip()} if out.exists() else set()
    with out.open("a") as fh:
        for key in keys:
            if key in done and key not in fd | closed:
                continue
            sp, t = manifest["species"][key], teacher[key]
            tick = time.perf_counter()
            row = dict(id=key, subset=sp["subset"], natoms=len(sp["symbols"]), charge=sp["charge"],
                       multiplicity=sp["unpaired"] + 1, s2_teacher=t["s2"])
            try:
                engine = Engine(model, options, kw, sp["numbers"], sp["positions_ang"], sp["charge"], sp["unpaired"],
                                tolerance=a.scf_tolerance, energy_tolerance=a.energy_tolerance,
                                iterations=a.iterations, fp64_scf=a.fp64_scf)
                ctx = engine.context()
                z = np.load(Path(a.dm_dir) / (key.replace("/", "__") + ".npz"))
                from pyscf import gto
                tmol = gto.M(atom=[(s_, tuple(p)) for s_, p in zip(sp["symbols"], sp["positions_ang"])],
                             unit="Angstrom", basis="def2-svpd", charge=sp["charge"], spin=sp["unpaired"], verbose=0)
                s_t, s_m = tmol.intor_symmetric("int1e_ovlp"), ctx.overlap.double().cpu().numpy()
                if s_t.shape != s_m.shape or np.abs(s_t - s_m).max() > 1e-8:
                    raise ValueError("model and teacher AO bases differ")
                guess = tuple(torch.as_tensor(z[x], device=ctx.overlap.device, dtype=torch.float64)
                              for x in ("alpha", "beta"))
                nel = ctx.mol.nelectron
                ref = engine.solve(ctx, (nel + sp["unpaired"]) // 2, (nel - sp["unpaired"]) // 2, guess)
                tick_f = time.perf_counter()
                g_m = engine.gradient(ctx, ref["state"])
                force_s = time.perf_counter() - tick_f
                g_t = np.asarray(t["grad_ha_bohr"]) / BOHR_ANG                     # Ha/A
                d = (g_m - g_t) * MEV_ANG
                row.update(converged=ref["converged"], residual=ref["residual"], iterations=ref["iterations"],
                           s2_model=ref["s2"], energy_error_mha=1000 * (ref["energy"] - t["energy_ha"]),
                           rmse_mev_ang=_rms(d), max_mev_ang=float(np.abs(d).max()),
                           teacher_force_rms_mev_ang=_rms(g_t * MEV_ANG), force_s=round(force_s, 2),
                           model_net_force_mev_ang=float(np.abs(g_m.sum(0)).max() * MEV_ANG),
                           grad_model_ha_ang=g_m.tolist(), grad_teacher_ha_ang=g_t.tolist())
                if key in closed:
                    row["closed_check"] = closed_shell_limit(engine, ctx)
                if key in fd:
                    row["fd_check"] = fd_report(engine, ref, g_m, np.eye(3 * row["natoms"]), a.fd_step)
                del ctx, ref
                row["contexts"] = engine.contexts
            except Exception as error:   # noqa: BLE001
                import traceback
                traceback.print_exc()
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            row["seconds"] = round(time.perf_counter() - tick, 1)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps({k: v for k, v in row.items() if not k.startswith("grad_")}), flush=True)
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ tmQM model
def _tm_labels(transfer):
    found = {}
    for kind, suffix in TM_KINDS.items():
        for path in Path(transfer).glob(f"*{suffix}.npz"):
            found.setdefault(path.name[: -len(f"{suffix}.npz")], {})[kind] = path
    return found


def tm_model(a):
    import torch
    from scripts.runtime_model import release_compositions
    model, settings, options, kw = _runtime(a.checkpoint)
    found = _tm_labels(a.transfer)
    codes = sorted(found)
    fd = {}
    for item in filter(None, a.fd.split(",")):
        code, _, kind = item.partition(":")
        fd.setdefault(code, set()).add(kind or "ox")
    closed = set(filter(None, a.closed_check.split(",")))
    only = {}
    for item in filter(None, a.only.split(",")):
        code, _, kind = item.partition(":")
        only.setdefault(code, set()).add(kind)
    if a.codes or fd or closed or only:
        codes = [c for c in codes if c in set(filter(None, a.codes.split(","))) | set(fd) | closed | set(only)]
    sized = sorted((int(json.loads(str(np.load(next(iter(found[c].values())))["meta"]))["natoms"]), c) for c in codes)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        sized = sized[i::n]
    out = Path(a.output)
    done = set()
    if out.exists():
        done = {r["code"] for r in map(json.loads, out.read_text().splitlines()) if "error" not in r}
    with out.open("a") as fh:
        for natoms, code in sized:
            if code in done and code not in set(fd) | closed | set(only):
                continue
            tick = time.perf_counter()
            row = dict(code=code, natoms=natoms, states={})
            try:
                metas = {k: json.loads(str(np.load(p)["meta"])) for k, p in found[code].items()}
                arrays = {k: np.load(p) for k, p in found[code].items()}
                first = next(iter(arrays.values()))
                numbers, positions = first["numbers"], np.asarray(first["positions_ang"])
                for z in arrays.values():
                    if not np.allclose(np.asarray(z["positions_ang"]), positions, atol=1e-6):
                        raise ValueError("state geometries differ")
                shift = dict(ox=1, red=-1, triplet=0)
                k0 = next(iter(metas))
                charge0 = int(metas[k0]["charge"]) - shift[k0]
                from scripts.tm_eval_tda import metal_of
                row.update(charge=charge0, metal=metal_of(numbers))
                engine = Engine(model, options, kw, numbers, positions, charge0, None, tolerance=a.scf_tolerance,
                                energy_tolerance=a.energy_tolerance, iterations=a.iterations, lindep=a.lindep,
                                fixed_count=a.fd_fixed_count, fp64_scf=a.fp64_scf)
                ctx = engine.context()
                if code in closed:
                    row["closed_check"] = closed_shell_limit(engine, ctx)
                for kind, meta in metas.items():
                    if not meta.get("converged"):
                        continue
                    if code in only and kind not in only[code]:
                        continue
                    z = arrays[kind]
                    nel = int(sum(int(x) for x in numbers)) - int(meta["charge"])
                    twos = int(meta["spin"])
                    na, nb = (nel + twos) // 2, (nel - twos) // 2
                    ca, cb = (torch.as_tensor(np.asarray(z[f"mo_coeff_occ_{s}"]), device=ctx.overlap.device,
                                              dtype=torch.float64) for s in ("alpha", "beta"))
                    tick_s = time.perf_counter()
                    ref = engine.solve(ctx, na, nb, (ca @ ca.mT, cb @ cb.mT))
                    scf_s = time.perf_counter() - tick_s
                    fallback = {k: v for k, v in ref["state"].lindep.items() if k.startswith(("uks_stall", "scf_fallback"))}
                    if not (ref["converged"] or ref["residual"] < TM_ACCEPT_RESIDUAL):
                        # not stationary: no force (TM_ACCEPT_RESIDUAL)
                        row["states"][kind] = dict(charge=int(meta["charge"]), multiplicity=twos + 1,
                                                   s2_teacher=meta.get("s2"), s2_model=ref["s2"], converged=False,
                                                   residual=ref["residual"], iterations=ref["iterations"],
                                                   lindep_removed=ref["lindep_removed"], lindep=ref["lindep"],
                                                   energy_error_mha=1000 * (ref["energy"] - float(meta["energy_total_ha"])),
                                                   scf_s=round(scf_s, 1), **fallback)
                        del ref
                        continue
                    tick_f = time.perf_counter()
                    g_m = engine.gradient(ctx, ref["state"])
                    force_s = time.perf_counter() - tick_f
                    g_t = np.asarray(z["grad_total_ha_per_bohr"]) / BOHR_ANG          # electronic, Ha/A
                    d = (g_m - g_t) * MEV_ANG
                    s = dict(charge=int(meta["charge"]), multiplicity=twos + 1, s2_teacher=meta.get("s2"),
                             s2_model=ref["s2"], converged=ref["converged"], residual=ref["residual"],
                             iterations=ref["iterations"], lindep_removed=ref["lindep_removed"], lindep=ref["lindep"],
                             energy_error_mha=1000 * (ref["energy"] - float(meta["energy_total_ha"])),
                             rmse_mev_ang=_rms(d), max_mev_ang=float(np.abs(d).max()),
                             teacher_force_rms_mev_ang=_rms(g_t * MEV_ANG),
                             model_net_force_mev_ang=float(np.abs(g_m.sum(0)).max() * MEV_ANG),
                             scf_s=round(scf_s, 1), force_s=round(force_s, 1), **fallback,
                             grad_model_ha_ang=g_m.tolist(), grad_teacher_ha_ang=g_t.tolist())
                    if kind in fd.get(code, ()):
                        dirs = (np.eye(3 * natoms) if a.fd_directions == 0
                                else _directions(3 * natoms, a.fd_directions, _seed(code + kind)))
                        s["fd_check"] = fd_report(engine, ref, g_m, dirs, a.fd_step)
                    row["states"][kind] = s
                    del ref
                del ctx
                row["contexts"] = engine.contexts
            except Exception as error:   # noqa: BLE001
                import traceback
                traceback.print_exc()
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            row["seconds"] = round(time.perf_counter() - tick, 1)
            row["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps({**{k: v for k, v in row.items() if k != "states"},
                              "states": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("grad_")}
                                         for k, v in row["states"].items()}}), flush=True)
            engine = None
            release_compositions()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


# ------------------------------------------------------------------------------------------------ generic check
def check(a):
    from scripts.uvvis_oscillators import read_geometries
    model, settings, options, kw = _runtime(a.checkpoint)
    geoms = {g[0]: g for g in read_geometries(a.geometries)}
    name, numbers, positions, _ = geoms[a.id]
    row = dict(id=a.id, natoms=len(numbers), charge=a.charge, multiplicity=a.unpaired + 1, family=settings["family"])
    tick = time.perf_counter()
    neutral = Engine(model, options, kw, numbers, positions, 0, 0, tolerance=a.scf_tolerance,
                     energy_tolerance=a.energy_tolerance, iterations=a.iterations)
    ctx = neutral.context()
    row["closed_check"] = closed_shell_limit(neutral, ctx)
    del ctx
    engine = Engine(model, options, kw, numbers, positions, a.charge, a.unpaired, tolerance=a.scf_tolerance,
                    energy_tolerance=a.energy_tolerance, iterations=a.iterations, fp64_scf=a.fp64_scf)
    ctx = engine.context()
    nel = ctx.mol.nelectron
    ref = engine.solve(ctx, (nel + a.unpaired) // 2, (nel - a.unpaired) // 2, None)
    g_m = engine.gradient(ctx, ref["state"])
    row.update(converged=ref["converged"], residual=ref["residual"], s2_model=ref["s2"], lindep=ref["lindep"],
               smooth_tau=ctx.timings.get("smooth_tau"), lindep_removed=ref["lindep_removed"])
    del ctx
    dirs = (np.eye(3 * len(numbers)) if a.fd_directions == 0
            else _directions(3 * len(numbers), a.fd_directions, _seed(a.id)))
    row["fd_check"] = fd_report(engine, ref, g_m, dirs, a.fd_step)
    row["seconds"] = round(time.perf_counter() - tick, 1)
    with Path(a.output).open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# ------------------------------------------------------------------------------------------------ summary
def _boot(sq, counts, n=10000, seed=0):
    """95% bootstrap interval over structures of the pooled RMSE (sq: per-structure sums of squared errors)."""
    sq, counts = np.asarray(sq, float), np.asarray(counts, float)
    if sq.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, sq.size, (n, sq.size))
    vals = np.sqrt(sq[idx].sum(1) / counts[idx].sum(1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# A state enters the summaries when its SCF from the teacher's state converged or stopped at the FP32 floor below the
# open-shell runtime's own tolerance (uks_scf: 3e-5, max |orthonormal commutator| element).  Above it the model's SCF
# is still moving: e.g. QM9 qm9_013231 anion at 9.5e-5 after 200 iterations slides on to another solution
# (force error 77 -> 164 meV/A after 2000 iterations), so its force is not that of a stationary state.
ACCEPT_RESIDUAL = 3e-5
# transition-metal states (tm-model, summarize --tm): only stationary states get a force, i.e. the UKS reached the
# tm-model SCF tolerance (--scf-tolerance, 1e-6); a state above it after the iteration budget and the UKS stall
# fallback (qm9_cs_open_shell._uks_stall_fallback) is reported unconverged without a force.  (Until 13 Nov 2026 the
# 3e-5 above: JOHJEW triplet 2.0e-5 / GUYJES reduced 1.1e-5 got forces of a non-stationary SCF.)
TM_ACCEPT_RESIDUAL = 1e-6


def _pool(rows):
    sq = [r["rmse_mev_ang"] ** 2 * 3 * r["natoms"] for r in rows]
    cnt = [3 * r["natoms"] for r in rows]
    return dict(n=len(rows), pooled_rmse_mev_ang=float(np.sqrt(sum(sq) / sum(cnt))) if cnt else None,
                median_rmse_mev_ang=float(np.median([r["rmse_mev_ang"] for r in rows])) if rows else None,
                max_rmse_mev_ang=float(max(r["rmse_mev_ang"] for r in rows)) if rows else None,
                pooled_ci95=_boot(sq, cnt),
                teacher_force_rms_median_mev_ang=float(np.median([r["teacher_force_rms_mev_ang"] for r in rows]))
                if rows else None)


def gmtkn_category(r):
    if r["charge"] == 0:
        return "neutral" if r["multiplicity"] == 1 else "neutral_radical"
    return {1: "cation", 2: "dication", -1: "anion"}.get(r["charge"], f"charge{r['charge']}")


def summarize(a):
    outdir = Path(a.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    printed = {}
    if a.gmtkn:
        rows = [r for f in a.gmtkn.split(",") for r in map(json.loads, Path(f).read_text().splitlines())
                if "rmse_mev_ang" in r]
        merged = {}
        for r in rows:                                    # later files (checks) add their check fields
            merged[r["id"]] = {**merged.get(r["id"], {}), **r}
        rows = [r for r in merged.values() if r["converged"] or r["residual"] < ACCEPT_RESIDUAL]
        for r in rows:
            r["category"] = gmtkn_category(r)
        cats = sorted({r["category"] for r in rows})
        summ = {c: _pool([r for r in rows if r["category"] == c]) for c in cats}
        summ["charged_or_open_shell"] = _pool([r for r in rows if r["category"] != "neutral"])
        summ["all"] = _pool(rows)
        checks = dict(fd=[dict(id=r["id"], **r["fd_check"]) for r in rows if "fd_check" in r],
                      closed_shell_limit=[dict(id=r["id"], **r["closed_check"]) for r in rows
                                          if "closed_check" in r and r["multiplicity"] == 1 and r["charge"] % 2 == 0])
        doc = dict(note="M1 analytic UKS forces (scripts/qm9_cs_open_shell.uks_forces) from the teacher's state against "
                        "CPU PySCF wB97X-D/def2-SVPD analytic gradients (grid level 4, grid response); electronic "
                        "forces (dispersion excluded on both sides); meV/A, RMSE over Cartesian components; pooled = "
                        "sqrt(sum sq / sum components), CI over structures",
                   summary=summ, checks=checks,
                   rows=[{k: v for k, v in r.items() if not k.startswith("grad_")} for r in rows])
        (outdir / "gmtkn55_forces.json").write_text(json.dumps(doc, indent=1))
        printed["gmtkn55"] = summ
    if a.qm9:
        rows = [r for f in a.qm9.split(",") for r in map(json.loads, Path(f).read_text().splitlines())
                if "rmse_mev_ang" in r]
        merged = {}
        for r in rows:
            merged[r["id"]] = {**merged.get(r["id"], {}), **r}
        rows = [r for r in merged.values() if r["converged"] or r["residual"] < ACCEPT_RESIDUAL]
        teacher = {}
        for f in filter(None, a.qm9_teacher.split(",")):
            teacher.update({t["id"]: t for t in map(json.loads, Path(f).read_text().splitlines())})
        for r in rows:
            r["kind"] = r["id"].split("/")[1]
            if r["id"] in teacher:                        # teacher HOMO > 0: the vertical anion is unbound in def2-SVPD
                r["teacher_homo_ha"], r["teacher_s2"] = teacher[r["id"]]["homo_ha"], teacher[r["id"]]["s2"]
        summ = {k: _pool([r for r in rows if r["kind"] == k]) for k in QM9_KINDS}
        summ["all"] = _pool(rows)
        summ["anion_teacher_homo_negative"] = sum(1 for r in rows if r["kind"] == "anion"
                                                  and r.get("teacher_homo_ha", 1.0) < 0)
        doc = dict(note="M1 analytic UKS forces of the vertical Delta-SCF states (cation, anion, triplet at the neutral "
                        "geometry) of the QM9 test-100 molecules, from the teacher's state, against GPU4PySCF UKS "
                        "wB97X-D/def2-SVPD analytic gradients (grid level 4, grid response); electronic forces; meV/A",
                   summary=summ, unconverged=sorted(set(merged) - {r["id"] for r in rows}),
                   rows=[{k: v for k, v in r.items() if not k.startswith("grad_")} for r in rows])
        (outdir / "qm9_dscf_forces.json").write_text(json.dumps(doc, indent=1))
        printed["qm9"] = summ
    if a.tm:
        rows = [r for f in a.tm.split(",") for r in map(json.loads, Path(f).read_text().splitlines())
                if "error" not in r]
        merged = {}
        for r in rows:
            old = merged.get(r["code"], {})
            # a later file (a rerun of single states, --only) replaces those states whole: an unconverged rerun
            # must not keep the earlier force
            merged[r["code"]] = {**old, **r, "states": {**old.get("states", {}), **r["states"]}}
        rows = list(merged.values())
        states = [dict(code=r["code"], metal=r.get("metal"), natoms=r["natoms"], kind=k, **{kk: vv for kk, vv in s.items()
                                                                                          if not kk.startswith("grad_")})
                  for r in rows for k, s in r["states"].items()]
        good = [s for s in states if (s["converged"] or s["residual"] < TM_ACCEPT_RESIDUAL) and "rmse_mev_ang" in s]
        summ = {k: _pool([s for s in good if s["kind"] == k]) for k in TM_KINDS}
        summ["all"] = _pool(good)
        # check runs (--tm-checks; possibly other overlap treatments, e.g. --lindep 1e-9 = full basis) only add checks,
        # each with the overlap treatment it ran with; the production states above stay as they are
        extra = [r for f in filter(None, a.tm_checks.split(",")) for r in map(json.loads, Path(f).read_text().splitlines())
                 if "error" not in r]
        checks = dict(fd=[dict(code=r["code"], kind=k, lindep=st.get("lindep"), lindep_removed=st.get("lindep_removed"),
                               **st["fd_check"]) for r in rows + extra for k, st in r["states"].items()
                          if "fd_check" in st],
                      closed_shell_limit=[dict(code=r["code"], **r["closed_check"]) for r in rows + extra
                                          if "closed_check" in r])
        doc = dict(note="M3 analytic UKS forces from the teacher's converged state against the GPU4PySCF B3LYP5/"
                        "def2-TZVP UKS gradients of the transfer labels (grid response); electronic forces; vertical "
                        "states at the neutral geometry; meV/A",
                   summary=summ, unconverged=[(s["code"], s["kind"], s["residual"]) for s in states if s not in good],
                   checks=checks, states=good)
        (outdir / "tmqm_forces.json").write_text(json.dumps(doc, indent=1))
        printed["tmqm"] = summ
    print(json.dumps(printed, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("gmtkn-teacher")
    t.add_argument("manifest")
    t.add_argument("--output", required=True)
    t.add_argument("--dm-dir", required=True)
    t.add_argument("--only", default="")
    q = sub.add_parser("qm9-teacher")
    q.add_argument("geometries")
    q.add_argument("--manifest-out", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--dm-dir", required=True)
    q.add_argument("--kinds", default="cation,anion,triplet")
    q.add_argument("--only", default="")
    q.add_argument("--shard", default="")
    for name in ("gmtkn-model", "tm-model", "check"):
        m = sub.add_parser(name)
        m.add_argument("checkpoint")
        if name == "gmtkn-model":
            m.add_argument("manifest")
            m.add_argument("--teacher", required=True)
            m.add_argument("--dm-dir", required=True)
            m.add_argument("--only", default="")
            m.add_argument("--fd", default="")
            m.add_argument("--closed-check", default="")
        elif name == "tm-model":
            m.add_argument("--transfer", required=True)
            m.add_argument("--codes", default="")
            m.add_argument("--only", default="", help="CODE:KIND,... only these states (reruns of single states)")
            m.add_argument("--shard", default="")
            m.add_argument("--fd", default="", help="CODE:KIND,... FD checks")
            m.add_argument("--fd-directions", type=int, default=0, help="0: all 3N components")
            m.add_argument("--closed-check", default="")
            m.add_argument("--lindep", type=float, default=None,
                           help="explicit hard overlap cutoff of every UKS SCF (checks only; default the runtime's)")
            m.add_argument("--fd-fixed-count", action="store_true",
                           help="FD displacements remove the reference's number of overlap directions")
        else:
            m.add_argument("geometries")
            m.add_argument("--id", required=True)
            m.add_argument("--charge", type=int, default=1)
            m.add_argument("--unpaired", type=int, default=1)
            m.add_argument("--fd-directions", type=int, default=4)
        m.add_argument("--fd-step", type=float, default=5e-3)
        m.add_argument("--scf-tolerance", type=float, default=1e-6)
        m.add_argument("--energy-tolerance", type=float, default=1e-8)
        m.add_argument("--iterations", type=int, default=200)
        m.add_argument("--fp64-scf", action="store_true", help="FP64 operators in the UKS SCF (checks)")
        m.add_argument("--output", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--gmtkn", default="")
    s.add_argument("--tm", default="")
    s.add_argument("--tm-checks", default="", help="tm-model check runs: contribute checks only")
    s.add_argument("--qm9", default="")
    s.add_argument("--qm9-teacher", default="", help="qm9-teacher rows (adds teacher HOMO and <S^2> to the rows)")
    s.add_argument("--output-dir", required=True)
    a = p.parse_args()
    dict(**{"gmtkn-teacher": gmtkn_teacher, "qm9-teacher": qm9_teacher, "gmtkn-model": gmtkn_model, "tm-model": tm_model, "check": check,
            "summarize": summarize})[a.cmd](a)


if __name__ == "__main__":
    main()
