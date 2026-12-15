#!/usr/bin/env python3
"""Train a periodic learned quadrature for the point (deformation) exchange of PBEh(40) water.

E_x = -(a/4)(2P - P0):K[P0] + E_points[P - P0] (scripts/periodic_pair_ri_k0.py, scripts/periodic_point_exchange.py).
The K0 part is fixed; the grid model that places the points (positions, weights) of E_points is trained on residual
targets of fixed-density exact-exchange labels (PBEh(40) records, scripts/generate_periodic_pbeh40_rvv10_record.py,
or their slim form, scripts/export_pbeh40_joint_slim.py):
  energy   E* = E_x - E_K0,          force F* = F_x - F_K0 (fixed P),
  operator (dE/dP)* C_occ = V_x C_occ + (a/2) K[P0] C_occ   (occupied columns: OO and OV blocks).
Loss: force + OV (all virtuals) + optional energy.  Parameter gradients of the force and operator terms use the
finite-difference mixed derivatives of scripts/train_w64_xc_tiled.py:
  d(c_F.F)/dtheta = -|c_F| d/de grad_theta E(R + e c_F/|c_F|),
  d(c_V.V)/dtheta = +|c_V| d/de grad_theta E(P + e U),  U = c_V/|c_V| = C_v D C_o^T + C_o D^T C_v^T,
where the density perturbation enters the point tables exactly as two extra low-rank factor blocks
(Phi U Phi^T = 1/2 [(A+B)(A+B)^T - (A-B)(A-B)^T], A = Phi C_o, B = Phi C_v D).

Usage: train_w64_exchange_grid.py --output DIR --labels DIR [DIR ...] [--rule 8 4 50] [--init XC_CHECKPOINT]
(the inner-drop defaults 3 / 1 belong to the semilocal rule; an exchange chart on --rule 8 4 50 is run with
--oxygen-inner-drop 2 --hydrogen-inner-drop 1, the runtime default since 21 Oct 2026)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG
ALPHA = 0.4


def load_frame(path, k0_engine, pseudo, device, cache):
    """Residual exchange targets of one label file / record (K0 part computed once and cached on the host)."""
    key = str(path)
    if key in cache:
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cache[key].items()}
    from scripts.check_periodic_point_exchange import reference_factor
    with np.load(path) as z:
        rec = {k: np.asarray(z[k]) for k in z.files if k in (
            "atomic_numbers", "positions_angstrom", "cell_angstrom", "cell_bohr", "basis_id", "density_matrix",
            "mo_coeff", "mo_occ", "occupied_coeff", "energy_exact_exchange_weighted_ha",
            "force_exchange_weighted_fixed_p_ha_per_bohr", "v_exact_exchange_weighted_occ",
            "v_exact_exchange_weighted_ao")}
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=device)  # noqa: E731
    occ = rec["mo_occ"] > 0
    c_o, c_v = T(rec["mo_coeff"][:, occ]), T(rec["mo_coeff"][:, ~occ])
    # labels store V C_occ for their occupied_coeff (= mo_coeff[:, occ]); records store the full operator
    v_occ = T(rec["v_exact_exchange_weighted_occ"]) if "v_exact_exchange_weighted_occ" in rec \
        else T(rec["v_exact_exchange_weighted_ao"]) @ c_o
    p0, l0 = reference_factor(rec, pseudo, device)
    r = T(rec["positions_angstrom"]) / BOHR_ANG
    cell = T(rec["cell_bohr"])
    p = T(rec["density_matrix"])
    x = r.clone().requires_grad_(True)
    k0 = k0_engine.operator(x, cell)
    e_k0 = -0.25 * ALPHA * (k0 * (2.0 * p - p0)).sum()
    f_k0 = -torch.autograd.grad(e_k0, x)[0]
    k0 = k0.detach()
    t = dict(r=r, cell=cell, numbers=[int(v) for v in rec["atomic_numbers"]], c_o=c_o, c_v=c_v, l0=l0,
             e=float(rec["energy_exact_exchange_weighted_ha"]) - float(e_k0),
             f=T(rec["force_exchange_weighted_fixed_p_ha_per_bohr"]) - f_k0.detach(),
             v_occ=v_occ + 0.5 * ALPHA * (k0 @ c_o))
    cache[key] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in t.items()}
    return t


class PointExchangeModel:
    """E_points(theta; R, coefficient blocks) on a learned periodic grid."""

    def __init__(self, tiled, options, pair_cutoff):
        self.tiled, self.options, self.pair_cutoff = tiled, options, pair_cutoff

    def energy(self, r, cell, numbers, plus, minus, frozen=None, value=None):
        from scripts.periodic_point_exchange import build_pair_plan, point_exchange_energy, point_tables
        from scripts.qm9_b97_tiled import build_plan
        from scripts.w64_tiled_xc import extend_table
        topology = frozen[0] if frozen is not None else None
        coords, weights, extended, topology = self.tiled.grid(r, cell, numbers, topology)
        if frozen is None:
            plan = build_plan(coords.detach(), extended.detach(), extend_table(self.tiled.base_table, topology[1]))
            pair = build_pair_plan(coords, cell, pair_cutoff=self.pair_cutoff)
        else:
            _, plan, pair = frozen
        y_plus = point_tables(coords, extended, plan, plus)
        y_minus = point_tables(coords, extended, plan, minus)
        e = point_exchange_energy(coords, weights, y_plus, y_minus, pair, self.options, value)
        return e, (topology, plan, pair), (coords, weights, extended, y_plus, y_minus)


def evaluate_frame(model, t):
    """Base pass: E, force, OV / OO blocks of dE/dP C_occ (no parameter graph kept)."""
    from scripts.periodic_point_exchange import point_exchange_action, point_table_adjoint
    r = t["r"].clone().requires_grad_(True)
    plus = math.sqrt(2.0) * t["c_o"]
    e, frozen, (coords, weights, extended, y_plus, y_minus) = model.energy(r, t["cell"], t["numbers"], plus, t["l0"])
    force = -torch.autograd.grad(e, r)[0]
    with torch.no_grad():
        _, act = point_exchange_action(coords.detach(), weights.detach(), y_plus.detach(), y_minus.detach(),
                                       frozen[2], model.options)
        xi = -0.5 * ALPHA * point_table_adjoint(frozen[1], act, coords, extended, plus.shape[0]) / math.sqrt(2.0)
    return float(e), force.detach(), xi, frozen


def metrics(e, force, xi, t):
    df = (force - t["f"]) * MEV
    dv = (xi - t["v_occ"]) * 1000
    ov = t["c_v"].mT @ dv
    oo = t["c_o"].mT @ dv
    return dict(force_rmse_mev_per_ang=float(df.square().mean().sqrt()), ov_rmse_mha=float(ov.square().mean().sqrt()),
                oo_rmse_mha=float(oo.square().mean().sqrt()), energy_error_mha=1000 * (e - t["e"]))


def train_step(model, t, params, a):
    """dL/dtheta into .grad; L = |dF|^2 (eV/A) + w_ov |dOV|^2 (mHa) + w_e dE^2 (mHa per atom)."""
    e, force, xi, frozen = evaluate_frame(model, t)
    natm = len(t["numbers"])
    # cotangents of the loss in force, operator (OV) and energy
    df = (force - t["f"]) * (MEV / 1000.0)                       # eV/A
    c_f = 2.0 * df * (MEV / 1000.0) / df.numel()                  # dL/dF (Ha/bohr units)
    resid = t["c_v"].mT @ (xi - t["v_occ"]) * 1000.0              # [nvir, nocc] mHa
    d = (2.0 * a.ov_weight / resid.numel()) * resid * 1000.0      # dL/dV_ov (Ha units)
    de = 1000.0 * (e - t["e"]) / natm
    loss = float(df.square().mean()) + a.ov_weight * float(resid.square().mean()) + a.energy_weight * de * de
    total = [torch.zeros_like(q) for q in params]
    # energy term: plain parameter gradient of E at the base geometry
    plus0 = math.sqrt(2.0) * t["c_o"]
    if a.energy_weight > 0:
        e_th, _, _ = model.energy(t["r"], t["cell"], t["numbers"], plus0, t["l0"], frozen)
        g = torch.autograd.grad(e_th, params, allow_unused=True)
        for acc, gp in zip(total, g):
            if gp is not None:
                acc.add_(gp, alpha=a.energy_weight * 2.0 * de * 1000.0 / natm)
    # force term: FD along the force cotangent
    norm = float(c_f.norm())
    if norm > 0:
        u = c_f / norm
        grads = []
        for sign in (1.0, -1.0):
            ed, _, _ = model.energy(t["r"] + sign * a.fd_step_r * u, t["cell"], t["numbers"], plus0, t["l0"], frozen)
            grads.append(torch.autograd.grad(ed, params, allow_unused=True))
        scale = -norm / (2.0 * a.fd_step_r)
        for acc, gp, gm in zip(total, *grads):
            if gp is not None:
                acc.add_(scale * (gp - gm))
    # operator term: FD along U = C_v D C_o^T + C_o D^T C_v^T, as low-rank factor blocks of the point tables
    cvd = t["c_v"] @ d                                            # [nao, nocc]
    x_ao = cvd @ t["c_o"].mT
    unorm = float(torch.linalg.norm(x_ao + x_ao.mT))              # |U|_F, U = 2 sym(C_v D C_o^T)
    if unorm > 0:
        s = math.sqrt(a.fd_step_p / (2.0 * unorm))
        grads = []
        for sign in (1.0, -1.0):
            first, second = (t["c_o"] + cvd) * s, (t["c_o"] - cvd) * s
            if sign < 0:
                first, second = second, first
            ed, _, _ = model.energy(t["r"], t["cell"], t["numbers"], torch.cat([plus0, first], 1),
                                    torch.cat([t["l0"], second], 1), frozen)
            grads.append(torch.autograd.grad(ed, params, allow_unused=True))
        # dL/dV : V = S : V with S = U / 2, so d(S:V)/dtheta = (|U| / 2) d/de grad_theta E(P + e U/|U|)
        scale = 0.5 * unorm / (2.0 * a.fd_step_p)
        for acc, gp, gm in zip(total, *grads):
            if gp is not None:
                acc.add_(scale * (gp - gm))
    for q, g in zip(params, total):
        q.grad = g
    return loss, metrics(e, force, xi, t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--labels", type=Path, nargs="+", required=True, help="label / record dirs (searched recursively)")
    p.add_argument("--valid-fraction", type=float, default=0.15)
    p.add_argument("--rule", type=int, nargs=3, default=[12, 5, 146], metavar=("O", "H", "ANGULAR"))
    p.add_argument("--oxygen-inner-drop", type=int, default=3)
    p.add_argument("--hydrogen-inner-drop", type=int, default=1)
    p.add_argument("--init", type=Path, default=None, help="checkpoint: shape-matching tensors are loaded")
    p.add_argument("--tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--width", type=float, default=0.25)
    p.add_argument("--pair-cutoff", type=float, default=8.0)
    p.add_argument("--ov-weight", type=float, default=0.512)
    p.add_argument("--energy-weight", type=float, default=0.0)
    p.add_argument("--fd-step-r", type=float, default=1e-3)
    p.add_argument("--fd-step-p", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr-trunk", type=float, default=5e-5)
    p.add_argument("--lr-heads", type=float, default=2e-4)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--accumulate", type=int, default=1, help="frames per optimizer step (gradients averaged)")
    p.add_argument("--train-limit", type=int, default=0, help="capacity test: train on the first N training frames")
    p.add_argument("--eval-on-train", action="store_true", help="evaluate on the training frames (with --train-limit)")
    a = p.parse_args()
    import scripts.m2_grid_model as recipe
    from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
    from scripts.periodic_point_exchange import exchange_options
    from scripts.w64_tiled_xc import PeriodicTiledXC, TiledPeriodicOptions
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    every = max(2, round(1.0 / a.valid_fraction))

    def split():
        """Stable hash split of the label files (labels may still be arriving: the training list is rescanned)."""
        import zlib
        files = sorted(f for d in a.labels for f in d.rglob("*.npz") if not f.name.endswith(".tmp.npz")
                       and "build" not in f.parts)
        held = [zlib.crc32(f.name.encode()) % every == 0 for f in files]
        return [f for f, h in zip(files, held) if not h], [f for f, h in zip(files, held) if h]

    def training_files():
        files = split()[0]
        return files[:a.train_limit] if a.train_limit > 0 else files

    train, valid = training_files(), split()[1][:a.eval_frames]
    if a.eval_on_train:
        valid = train[:a.eval_frames]
    with np.load(train[0]) as z:
        first = {k: np.asarray(z[k]) for k in ("atomic_numbers", "positions_angstrom", "cell_angstrom")}
    first["cell_bohr"] = first["cell_angstrom"] / BOHR_ANG
    first["basis_id"] = np.asarray("gth-dzvp")
    ns = argparse.Namespace(output=a.output / "build", architecture_config=a.architecture_config, pseudo=a.pseudo,
                            equiformer_root=a.equiformer_root, lab_frame=1, trunk_cutoff_angstrom=None,
                            oxygen_shells=a.rule[0], hydrogen_shells=a.rule[1], angular=a.rule[2],
                            saturation_margin=2.2, local_training_tile=256, becke_inner_bohr=10.0,
                            becke_outer_bohr=6.0 / BOHR_ANG, oxygen_inner_drop=a.oxygen_inner_drop,
                            hydrogen_inner_drop=a.hydrogen_inner_drop)
    _, controller, functional, payload = recipe.build(first, ns)
    if a.init is not None:
        state = torch.load(a.init, map_location="cuda", weights_only=False)
        state = state.get("controller_state", state)
        own = controller.state_dict()
        kept = {k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        controller.load_state_dict(kept, strict=False)
        print(json.dumps(dict(init=str(a.init), loaded=len(kept), skipped=len(state) - len(kept))), flush=True)
    tiled = PeriodicTiledXC(functional, TiledPeriodicOptions(ao_threshold=1e-8))
    model = PointExchangeModel(tiled, exchange_options(width=a.width, pair_cutoff=a.pair_cutoff,
                                                       reference_threshold=0.0), a.pair_cutoff)   # threshold would drop the FD factor blocks
    k0_engine = PeriodicPairRIK0(a.tables, first["atomic_numbers"], fit_cutoff=10.0, gemm_dtype=torch.float32)
    dev = functional.cell.device
    cache = {}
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

    write(dict(event="setup", rule=payload["name"], train=len(train), validation=len(valid)))

    def evaluate(step):
        tick = time.perf_counter()
        rows = []
        for f in valid:
            t = load_frame(f, k0_engine, a.pseudo, dev, cache)
            e, force, xi, _ = evaluate_frame(model, t)
            rows.append(metrics(e, force, xi, t))
        torch.cuda.empty_cache()
        keys = ("force_rmse_mev_per_ang", "ov_rmse_mha", "oo_rmse_mha")
        out = {k: float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in keys}
        out["energy_error_mha_per_atom_rms"] = float(np.sqrt(np.mean([(r["energy_error_mha"] / 192) ** 2 for r in rows])))
        out["force_frame_max_mev_per_ang"] = float(max(r["force_rmse_mev_per_ang"] for r in rows))
        write(dict(event="evaluation", step=step, frames=len(rows), seconds=time.perf_counter() - tick, **out))
        return out

    best = None
    evaluate(0)
    order = []
    for step in range(1, a.steps + 1):
        tick = time.perf_counter()
        summed = [torch.zeros_like(q) for q in params]
        losses, diags, names = [], [], []
        for _ in range(a.accumulate):
            if not order:
                train = training_files()    # pick up labels written since the last epoch
                order = random.sample(range(len(train)), len(train))
            f = train[order.pop()]
            t = load_frame(f, k0_engine, a.pseudo, dev, cache)
            loss_f, diag_f = train_step(model, t, params, a)
            for acc, q in zip(summed, params):
                if q.grad is not None:
                    acc.add_(q.grad, alpha=1.0 / a.accumulate)
            losses.append(loss_f); diags.append(diag_f); names.append(f.name)
        for q, g in zip(params, summed):
            q.grad = g
        loss = float(np.mean(losses))
        diag = {k: float(np.sqrt(np.mean([d[k] ** 2 for d in diags]))) if "rmse" in k else float(np.mean([d[k] for d in diags]))
                for k in diags[0]}
        f = type("F", (), {"name": ",".join(names)})
        finite = all(torch.isfinite(q.grad).all() for q in params if q.grad is not None)
        norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip)) if finite else float("nan")
        if finite:
            optimizer.step()
        scheduler.step()
        write(dict(event="update", step=step, file=f.name, loss=loss, grad_norm=norm,
                   seconds=time.perf_counter() - tick, **diag))
        if step % a.eval_every == 0 or step == a.steps:
            result = evaluate(step)
            state = dict(step=step, controller_state=controller.state_dict(), rule=payload,
                         args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, validation=result)
            torch.save(state, a.output / "last.pt")
            if best is None or result["force_rmse_mev_per_ang"] < best:
                best = result["force_rmse_mev_per_ang"]
                torch.save(state, a.output / "best.pt")


if __name__ == "__main__":
    main()
