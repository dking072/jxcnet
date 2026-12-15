#!/usr/bin/env python3
"""Fast periodic W64 revPBE XC quadrature training: tiled first-order passes + finite-difference mixed gradients.

The controller is that of scripts/m2_grid_model.py (QM9 recipe: 12/5 x 146, lab frame,
cell saturation 2.2; loss = MSE(F_xc - F*)[eV/A]^2 + 0.512 MSE(OV)[mHa]^2 + 0.05 MSE(valence VV)[mHa]^2); every
pass runs through scripts/w64_tiled_xc.PeriodicTiledXC (neighbour-list Becke over periodic images, screened image
AOs, closed-form first-order adjoints) instead of a second-order periodic tape.  One update:

1. base pass: E, F = -dE/dR, V = dE/dP at the frame's density; loss L(F, V); c_F = dL/dF, c_V = dL/dV;
2. d/dtheta (c_F . F) = -|c_F| d/de grad_theta E(R + e c_F/|c_F|) and d/dtheta (c_V . V) = |c_V| d/de grad_theta
   E(P + e c_V/|c_V|), each a central difference of two first-order parameter gradients at the base pass's frozen
   wrap / image list / tile plan.

Usage: train_w64_xc_tiled.py --output DIR [--manifest M --targets T ...] [--init W64 checkpoint]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import scripts.m2_grid_model as recipe

EV_PER_HA = 27.211386245988
BOHR_ANG = 0.529177210903


def frame_tensors(arrays, device):
    T = lambda k: torch.as_tensor(np.asarray(arrays[k][0]), dtype=torch.float64, device=device)  # noqa: E731
    counts = int(np.asarray(arrays["valence_virtual_count"]).flat[0])
    virtual = T("virtual_coeff")
    return dict(r=T("positions_angstrom") / BOHR_ANG, p=T("density_matrix"), f=T("target_force_xc_ha_per_bohr"),
                v=T("target_vxc_ao"), occ=T("occupied_coeff"), vir=virtual, val=virtual[:, :counts],
                e=float(np.asarray(arrays["target_energy_xc_ha"]).reshape(-1)[0]),
                numbers=[int(z) for z in np.asarray(arrays["atomic_numbers"][0])])


def component_record_tensors(path, component, device):
    """A single-file periodic component record (scripts/generate_periodic_pbeh40_rvv10_record.py): the targets of one
    component (energy_<c>_ha / v_<c>_ao / force_<c>_fixed_p_ha_per_bohr) at the stored SCF density."""
    names = {"semilocal": ("energy_semilocal_xc_ha", "v_semilocal_ao", "force_semilocal_fixed_p_ha_per_bohr")}[component]
    with np.load(path) as z:
        T = lambda k: torch.as_tensor(np.asarray(z[k]), dtype=torch.float64, device=device)  # noqa: E731
        numbers = [int(v) for v in z["atomic_numbers"]]
        occ = np.asarray(z["mo_occ"])
        virtual = torch.as_tensor(np.asarray(z["mo_coeff"])[:, occ == 0], dtype=torch.float64, device=device)
        nocc = int((occ > 0).sum())
        valence = max(1, 6 * numbers.count(8) - nocc)         # accepted W16/W64 rule: 6 N_water - N_occ
        t = dict(r=T("positions_angstrom") / BOHR_ANG, p=T("density_matrix"), f=T(names[2]), v=T(names[1]),
                 occ=T("occupied_coeff"), vir=virtual, val=virtual[:, :valence],
                 e=float(np.asarray(z[names[0]]).reshape(-1)[0]), numbers=numbers)
        cell = T("cell_bohr")
    return t, cell


def loss_terms(force, operator, t):
    """Periodic W64 XC loss and its RMS diagnostics (force in eV/A, operator blocks in mHa)."""
    v = 0.5 * (operator + operator.mT) - t["v"]
    ov = 1000.0 * t["occ"].mT @ v @ t["vir"]
    vv = 1000.0 * t["val"].mT @ v @ t["val"]
    df = (force - t["f"]) * (EV_PER_HA / BOHR_ANG)
    fsq, ovsq, vvsq = df.square().mean(), ov.square().mean(), vv.square().mean()
    return fsq + 0.512 * ovsq + 0.05 * vvsq, dict(force_rmse_mev_per_ang=1000 * float(fsq.sqrt()),
                                                  ov_rmse_mha=float(ovsq.sqrt()), valence_vv_rmse_mha=float(vvsq.sqrt()))


def base_pass(tiled, cell, t, *, need_operator=True):
    r = t["r"].clone().requires_grad_(True)
    p = t["p"].clone().requires_grad_(need_operator)
    e, frozen, info = tiled.energy(r, cell, t["numbers"], p)
    if need_operator:
        operator, gradient = torch.autograd.grad(e, (p, r))
    else:
        operator, gradient = None, torch.autograd.grad(e, r)[0]
    return float(e), -gradient, operator, frozen, info


def fd_pairs(t, c_f, c_v, step_r, step_p, joint=False):
    """Central partner pairs [(scale, (r+, p+), (r-, p-))] whose scale * (dE/dtheta(+) - dE/dtheta(-)) sum to
    d(c_F.F + c_V.V)/dtheta (F = -dE/dR, V = dE/dP).  ``joint``: one pair along (dR, dP) = tau (-c_F, c_V), tau
    keeping each displacement within its own step (two energy passes instead of four)."""
    nf, nv = float(c_f.norm()), float(c_v.norm())
    if joint:
        taus = [s / n for s, n in ((step_r, nf), (step_p, nv)) if n > 0.0]
        if not taus:
            return []
        tau = min(taus)
        return [(0.5 / tau, (t["r"] - tau * c_f, t["p"] + tau * c_v), (t["r"] + tau * c_f, t["p"] - tau * c_v))]
    pairs = []
    # F = -dE/dR: d(c_F.F)/dtheta = -|c_F| dE_theta/de ; V = dE/dP: d(c_V.V)/dtheta = +|c_V| dE_theta/de
    if nf > 0.0:
        u = c_f / nf
        pairs.append((-nf / (2.0 * step_r), (t["r"] + step_r * u, t["p"]), (t["r"] - step_r * u, t["p"])))
    if nv > 0.0:
        u = c_v / nv
        pairs.append((nv / (2.0 * step_p), (t["r"], t["p"] + step_p * u), (t["r"], t["p"] - step_p * u)))
    return pairs


def train_step(tiled, cell, t, params, *, step_r, step_p, joint=False):
    """Fill .grad of ``params`` with dL/dtheta; returns the base-pass loss and diagnostics (``joint``: fd_pairs)."""
    e, force, operator, (topology, plan), info = base_pass(tiled, cell, t)
    f_leaf = force.detach().requires_grad_(True)
    v_leaf = operator.detach().requires_grad_(True)
    loss, diag = loss_terms(f_leaf, v_leaf, t)
    c_f, c_v = torch.autograd.grad(loss, (f_leaf, v_leaf))
    c_v = 0.5 * (c_v + c_v.mT)
    total = [torch.zeros_like(q) for q in params]
    for scale, *partners in fd_pairs(t, c_f, c_v, step_r, step_p, joint):
        grads = []
        for r, p in partners:
            ed, _, _ = tiled.energy(r, cell, t["numbers"], p, topology=topology, plan=plan)
            grads.append(torch.autograd.grad(ed, params, allow_unused=True))
        for acc, gp, gm in zip(total, *grads):
            if gp is not None:
                acc.add_(scale * (gp - gm))
    for q, g in zip(params, total):
        q.grad = g
    return float(loss), dict(diag, energy_error_mha=1000 * (e - t["e"]), **{k: info[k] for k in
                                                                              ("points", "extended_atoms")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=recipe.PILOT / "data/manifest_local.json")
    p.add_argument("--targets", type=Path, default=recipe.PILOT / "data/remote")
    p.add_argument("--architecture-config", type=Path, default=recipe.PILOT / "parent/w64-qualify-o16-h8-a110.json")
    p.add_argument("--pseudo", type=Path, default=recipe.PILOT / "parent/GTH_REVPBE_H_O")
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--component-records", type=Path, nargs="*", default=None,
                   help="single-file component records (dirs, searched recursively) instead of --manifest/--targets")
    p.add_argument("--component", default="semilocal", help="target component of --component-records")
    p.add_argument("--integrand", choices=["revpbe", "pbeh40-semilocal"], default="revpbe")
    p.add_argument("--valid-fraction", type=float, default=0.2,
                   help="component records: hold out every k-th file (sorted) with k = round(1 / fraction)")
    p.add_argument("--oxygen-shells", type=int, default=12)
    p.add_argument("--hydrogen-shells", type=int, default=5)
    p.add_argument("--angular", type=int, default=146)
    p.add_argument("--oxygen-inner-drop", type=int, default=0, help="innermost O shells removed (of --oxygen-shells)")
    p.add_argument("--hydrogen-inner-drop", type=int, default=0)
    p.add_argument("--lab-frame", type=int, default=1)
    p.add_argument("--saturation-margin", type=float, default=2.2)
    p.add_argument("--trunk-cutoff-angstrom", type=float, default=None)
    p.add_argument("--becke-cutoff-bohr", type=float, default=10.0)
    p.add_argument("--ao-threshold", type=float, default=1e-7)
    p.add_argument("--gemm", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--fd-step-r", type=float, default=1e-3, help="bohr, along the unit force cotangent (all atoms)")
    p.add_argument("--fd-step-p", type=float, default=1e-3, help="along the unit operator cotangent")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr-trunk", type=float, default=1e-4)
    p.add_argument("--lr-heads", type=float, default=2e-4)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-frames", type=int, default=65)
    p.add_argument("--train-frames", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="continue from OUTPUT/last.pt (controller, optimizer, scheduler, step, sample order, RNG)")
    p.add_argument("--wall-limit-hours", type=float, default=None,
                   help="stop cleanly (resume state saved) once this much wall time has elapsed")
    a = p.parse_args()
    started = time.perf_counter()
    from scripts.w64_records import load_record
    from scripts.w64_records import _arrays, _stack, _target_path
    from scripts.w64_tiled_xc import PeriodicTiledXC, TiledPeriodicOptions
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if a.component_records:
        files = sorted(f for d in a.component_records for f in d.rglob("*.npz"))
        every = max(2, round(1.0 / a.valid_fraction))
        records = [dict(task=i, local_record=str(f), split="validation" if i % every == every - 1 else "train",
                        component_file=str(f)) for i, f in enumerate(files)]
        on_disk = records
    else:
        records = json.loads(a.manifest.read_text())["records"]
        on_disk = [r for r in records if r.get("local_record") and Path(r["local_record"]).exists()
                   and _target_path(a.targets, r).exists()]
    train = [r for r in on_disk if r["split"] == "train"][:a.train_frames or None]
    valid = [r for r in on_disk if r["split"] == "validation"][:a.eval_frames]
    a.local_training_tile, a.becke_inner_bohr, a.becke_outer_bohr = 256, 10.0, 6.0 / BOHR_ANG
    _, controller, functional, payload = recipe.build(load_record(train[0]["local_record"]), a)
    if a.init is not None:
        state = torch.load(a.init, map_location="cuda", weights_only=False)
        state = state.get("controller_state", state)
        own = controller.state_dict()
        kept = {k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        controller.load_state_dict(kept, strict=False)
        print(json.dumps(dict(init=str(a.init), loaded=len(kept), skipped=len(state) - len(kept))), flush=True)
    tiled = PeriodicTiledXC(functional, TiledPeriodicOptions(
        ao_threshold=a.ao_threshold, becke_cutoff_bohr=a.becke_cutoff_bohr,
        gemm_dtype=torch.float64 if a.gemm == "fp64" else torch.float32), integrand=a.integrand)
    dev = functional.cell.device
    cache = {}

    def frame(row):
        key = int(row["task"])
        if key not in cache:
            if "component_file" in row:
                cache[key] = component_record_tensors(Path(row["component_file"]), a.component, "cpu")
            else:
                arrays = _stack([_arrays(row, a.targets)])
                cache[key] = (frame_tensors(arrays, "cpu"), torch.as_tensor(np.asarray(arrays["cell_bohr"][0]),
                                                                            dtype=torch.float64))
            if len(cache) > 48:
                cache.pop(next(iter(cache)))
        t, cell = cache[key]
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()}, cell.to(dev)

    print(json.dumps(dict(event="setup", rule=payload["name"], train=len(train), validation=len(valid))), flush=True)
    trunk = [q for n, q in controller.named_parameters() if n.startswith("backbone.") and q.requires_grad]
    heads = [q for n, q in controller.named_parameters() if not n.startswith("backbone.") and q.requires_grad]
    params = trunk + heads
    optimizer = torch.optim.Adam([dict(params=trunk, lr=a.lr_trunk), dict(params=heads, lr=a.lr_heads)])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / max(a.steps, 1))))
    a.output.mkdir(parents=True, exist_ok=True)
    log = (a.output / "metrics.jsonl").open("a")

    def write(row):
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    def evaluate(step):
        tick = time.perf_counter()
        rows = []
        for row in valid:
            t, cell = frame(row)
            _, force, operator, _, _ = base_pass(tiled, cell, t)
            rows.append(loss_terms(force, operator, t)[1])
        keys = ("force_rmse_mev_per_ang", "ov_rmse_mha", "valence_vv_rmse_mha")
        result = {k: float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in keys}
        result["force_frame_p95_mev_per_ang"] = float(np.percentile([r["force_rmse_mev_per_ang"] for r in rows], 95))
        result["force_frame_max_mev_per_ang"] = float(max(r["force_rmse_mev_per_ang"] for r in rows))
        torch.cuda.empty_cache()
        write(dict(event="evaluation", step=step, frames=len(rows), seconds=time.perf_counter() - tick, **result))
        return result

    best = None
    bad = set()
    order = []
    first = 1
    resume_path = a.output / "last.pt"
    if a.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cuda", weights_only=False)
        if "optimizer_state" in saved:
            controller.load_state_dict(saved["controller_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            scheduler.load_state_dict(saved["scheduler_state"])
            best, bad, order = saved["best"], set(saved["bad"]), list(saved["order"])
            random.setstate(saved["python_rng"])
            torch.set_rng_state(saved["torch_rng"])
            first = int(saved["step"]) + 1
            write(dict(event="resume", step=int(saved["step"]), best=best))
    if first == 1:
        evaluate(0)

    def save_last(step, validation):
        state = dict(step=step, controller_state=controller.state_dict(), rule=payload,
                     args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                     validation=validation, optimizer_state=optimizer.state_dict(),
                     scheduler_state=scheduler.state_dict(), best=best, bad=sorted(bad), order=list(order),
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state())
        torch.save(state, a.output / "last.pt.tmp")
        os.replace(a.output / "last.pt.tmp", a.output / "last.pt")
        return state

    for step in range(first, a.steps + 1):
        if a.wall_limit_hours is not None and time.perf_counter() - started > 3600.0 * a.wall_limit_hours:
            save_last(step - 1, None)
            write(dict(event="wall_limit", step=step - 1))
            return
        if not order:
            order = [i for i in random.sample(range(len(train)), len(train)) if int(train[i]["task"]) not in bad]
        index = order.pop()
        row = train[index]
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        try:
            t, cell = frame(row)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:   # incomplete transfer: drop the frame
            write(dict(event="skip_frame", step=step, task=int(row["task"]), error=f"{type(exc).__name__}: {exc}"))
            bad.add(int(row["task"]))
            continue
        loss, diag = train_step(tiled, cell, t, params, step_r=a.fd_step_r, step_p=a.fd_step_p)
        finite = all(torch.isfinite(q.grad).all() for q in params if q.grad is not None)
        norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip)) if finite else float("nan")
        if finite:
            optimizer.step()
        scheduler.step()
        write(dict(event="update", step=step, task=int(row["task"]), loss=loss, grad_norm=norm,
                   seconds=time.perf_counter() - tick, **diag))
        if step % a.eval_every == 0 or step == a.steps:
            result = evaluate(step)
            improved = best is None or result["force_rmse_mev_per_ang"] < best
            if improved:
                best = result["force_rmse_mev_per_ang"]
            state = save_last(step, result)
            if improved:
                torch.save({k: state[k] for k in ("step", "controller_state", "rule", "args", "validation")},
                           a.output / "best.pt")
    write(dict(event="done", step=a.steps, best=best))


if __name__ == "__main__":
    main()
