#!/usr/bin/env python3
"""M2's two learned quadratures on one shared trunk, trained like M1 (scripts/train_qm9_cs.py).

The semilocal XC grid (12/5 x 146, inner drops 3/1) and the point-exchange chart (8/4 x 50, inner drops 2/1) are two
sets of CDF heads on one periodic Equiformer trunk.  Each is fitted to its own exact fixed-density PBEh(40) target at
the record's SCF density, so their errors cannot cancel:
  semilocal  0.6 PBE-x + PBE-c on the XC grid  vs  energy_semilocal_xc / v_semilocal_ao / force_semilocal_fixed_p
             (scripts/train_w64_xc_tiled.py, integrand "pbeh40-semilocal");
  exchange   E_points[P - P0] on the exchange chart  vs  the exact weighted exchange minus the pair-RI K0 part
             (scripts/train_w64_exchange_grid.py).
Every PBEh(40) record carries both targets, so each update evaluates both components on one frame and sums their
trunk gradients (the joint loss's gradient; each head set sees only its own component).

Default recipe (26 Oct): cold start as M1 (random trunk and both head sets, no --init-*), the exchange chart's trunk
layout shared (--trunk-from x), one loss throughout (--loss m2oo), trunk 1e-4 / heads 2e-4, 100 warmup updates,
cosine over 4000 updates.  The final model is best_xc.pt / best_x.pt (best validation step).

Loss per component (--loss m2oo, default): the M2 trainers' weights plus M1's OO term at 0.1 OV,
  semilocal  mean(dF^2) + 0.512 mean(dOV^2) + 0.0512 mean(dOO^2) + 0.05 mean(dVV^2)
  exchange   mean(dF^2) + 0.512 mean(dOV^2) + 0.0512 mean(dOO^2)                (F in eV/A, blocks in mHa)
with VV the valence virtuals (6 N_water - N_occ).  The exchange term has no VV: the point exchange's training action
gives the occupied columns dE/dP C_occ only.  The OO term trains the occupied levels (HOMO, S1 vertical); from a cold
start it costs no SCF force.  --loss m2: the same without OO.  --loss m1: M1's
teacher loss (scripts.qm9_cs_contract.teacher_loss) divided by 400, mean(dF^2) + (1/144) [0.1 dOO^2 + dOV^2 + dVV^2];
it weights the exchange OV ~70x less than m2 (warm heads-only test: LUMO -0.14 eV, one S1 state flip).
Parameter gradients of the force and operator terms are central differences of first-order parameter gradients
along the loss cotangents (no second-order tape), as in the two M2 trainers.

Outputs: last.pt / best.pt (both controllers, optimizer state in last.pt) and best_xc.pt / best_x.pt, plain
{"controller_state": ...} files that scripts.pbeh40_fast_scf.FastPBEh40 loads as checkpoint / exchange_checkpoint
(both carry the same trunk).

Usage: train_w64_joint_grid.py --output DIR --records DIR [DIR ...] [--exclude NAMES.txt] [--init-xc XC.pt]
       [--init-x X.pt] [--trunk-from x|xc] [--loss m2oo|m2|m1] [--resume] [--wall-limit-hours H]
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
import random
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
EV_PER_HA = 27.211386245988
MEV = 27211.386245988 / BOHR_ANG
ALPHA = 0.4
WEIGHTS = dict(m1=dict(xc=dict(oo=0.1 / 144.0, ov=1.0 / 144.0, vv=1.0 / 144.0), x=dict(oo=0.1 / 144.0, ov=1.0 / 144.0)),
               m2=dict(xc=dict(oo=0.0, ov=0.512, vv=0.05), x=dict(oo=0.0, ov=0.512)),
               # M2 weights with M1's OO = 0.1 OV (the M2 loss leaves OO, hence the occupied levels / HOMO, untrained)
               m2oo=dict(xc=dict(oo=0.0512, ov=0.512, vv=0.05), x=dict(oo=0.0512, ov=0.512)))


def xc_loss(force, operator, t, w):
    """Semilocal loss and RMS diagnostics (force eV/A, blocks mHa)."""
    v = 0.5 * (operator + operator.mT) - t["v"]
    oo = 1000.0 * t["occ"].mT @ v @ t["occ"]
    ov = 1000.0 * t["occ"].mT @ v @ t["vir"]
    vv = 1000.0 * t["val"].mT @ v @ t["val"]
    df = (force - t["f"]) * (EV_PER_HA / BOHR_ANG)
    dfo = df + pulay_force(oo / 1000.0, t["occ"], t) * (EV_PER_HA / BOHR_ANG) if "ipovlp" in t else df
    ovw = ov * t["gw"].mT if "gw" in t else ov
    fsq, oosq, ovsq, vvsq = dfo.square().mean(), oo.square().mean(), ovw.square().mean(), vv.square().mean()
    loss = fsq + w["oo"] * oosq + w["ov"] * ovsq + w["vv"] * vvsq
    return loss, dict(force_rmse_mev_per_ang=1000 * float(df.square().mean().sqrt()),
                      force_on_rmse_mev_per_ang=1000 * float(fsq.sqrt()), oo_rmse_mha=float(oosq.sqrt()),
                      ov_rmse_mha=float(ov.square().mean().sqrt()), ovw_rmse_mha=float(ovsq.sqrt()),
                      vv_rmse_mha=float(vv.square().mean().sqrt()))


def xc_step(tiled, cell, t, params, w, a):
    """Semilocal parameter gradient (list over ``params``), loss and diagnostics."""
    from scripts.train_w64_xc_tiled import base_pass, fd_pairs
    e, force, operator, (topology, plan), info = base_pass(tiled, cell, t)
    f_leaf = force.detach().requires_grad_(True)
    v_leaf = operator.detach().requires_grad_(True)
    loss, diag = xc_loss(f_leaf, v_leaf, t, w)
    c_f, c_v = torch.autograd.grad(loss, (f_leaf, v_leaf))
    c_v = 0.5 * (c_v + c_v.mT)
    total = [torch.zeros_like(q) for q in params]
    for scale, *partners in fd_pairs(t, c_f, c_v, a.fd_step_r, a.fd_step_p, joint=a.joint_fd):
        grads = []
        for r, p in partners:
            ed, _, _ = tiled.energy(r, cell, t["numbers"], p, topology=topology, plan=plan)
            grads.append(torch.autograd.grad(ed, params, allow_unused=True))
        for acc, gp, gm in zip(total, *grads):
            if gp is not None:
                acc.add_(scale * (gp - gm))
    return float(loss), total, dict(diag, energy_error_mha=1000 * (e - t["e"]), points=info["points"])


def x_blocks(force, xi, t):
    df = (force - t["f"]) * (MEV / 1000.0)                        # eV/A
    dv = (xi - t["v_occ"]) * 1000.0                                # mHa, occupied columns
    return df, t["c_o"].mT @ dv, t["c_v"].mT @ dv


def x_diag(df, oo, ov, e, t):
    return dict(force_rmse_mev_per_ang=1000 * float(df.square().mean().sqrt()), oo_rmse_mha=float(oo.square().mean().sqrt()),
                ov_rmse_mha=float(ov.square().mean().sqrt()), energy_error_mha=1000 * (e - t["e"]),
                ovw_rmse_mha=float((ov * t["gw"] if "gw" in t else ov).square().mean().sqrt()))


def x_loss(force, xi, e, t, w):
    """Exchange loss (a graph in force and xi) and diagnostics: force in eV/A (fixed P, plus the Pulay term of the OO
    error with --pulay-force), OO / OV blocks in mHa (OV over the gap with --ov-gap-weights)."""
    df, oo, ov = x_blocks(force, xi, t)
    dfo = df + pulay_force(oo / 1000.0, t["c_o"], t) * (MEV / 1000.0) if "ipovlp" in t else df
    ovw = ov * t["gw"] if "gw" in t else ov
    loss = dfo.square().mean() + w["oo"] * oo.square().mean() + w["ov"] * ovw.square().mean()
    return loss, dict(x_diag(df, oo, ov, e, t), force_on_rmse_mev_per_ang=1000 * float(dfo.square().mean().sqrt()))


def overlap_derivatives(path, pseudo):
    """<d mu / dr | nu> at the Gamma point [3, nao, nao] and the atom of every AO (the record's cell)."""
    from model.periodic.periodic_cell import build_periodic_cell
    with np.load(path) as z:
        rec = {k: np.asarray(z[k]) for k in ("atomic_numbers", "positions_angstrom", "cell_angstrom", "basis_id")}
    cell = build_periodic_cell(rec, pseudo, precision=1e-10)
    d = torch.as_tensor(np.asarray(cell.pbc_intor("int1e_ipovlp", comp=3, hermi=0)), dtype=torch.float64)
    atom = torch.as_tensor(np.concatenate([np.full(s[3] - s[2], i) for i, s in enumerate(cell.aoslice_by_atom())]))
    return d, atom


def pulay_force(d_oo, c_o, t):
    """Force (Ha/bohr) of an occupied-block operator error d_oo (Ha) through the energy-weighted density
    W = 2 C_o F_oo C_o^T, which the SCF force takes from the model and the fixed-P force target leaves out:
    F_A = -2 sum_{mu in A} (D W)_mu,mu, D = <d mu / dr | nu> (matches the records' force_pulay to 4e-16)."""
    dw = 2.0 * c_o @ (0.5 * (d_oo + d_oo.mT)) @ c_o.mT
    per_ao = torch.einsum("xmn,nm->mx", t["ipovlp"], dw)
    natm = int(t["ao_atom"][-1]) + 1
    return -2.0 * torch.zeros(natm, 3, dtype=per_ao.dtype, device=per_ao.device).index_add_(0, t["ao_atom"], per_ao)


def gap_weights(mo_energy, nocc, nvir):
    """[nvir, nocc] OV weights 1 / (e_a - e_i), normalized to mean square 1: the OV loss then measures the first-order
    orbital rotation (density) error of an OV operator error, which drives the SCF relaxation part of the force."""
    e = torch.as_tensor(mo_energy, dtype=torch.float64)
    assert e.numel() == nocc + nvir, (e.numel(), nocc, nvir)
    gw = 1.0 / (e[nocc:, None] - e[None, :nocc])
    return gw / gw.square().mean().sqrt()


def x_step(model, t, params, w, a):
    """Exchange parameter gradient: scripts/train_w64_exchange_grid.train_step with the OO block added to the operator
    cotangent (U = 2 sym(X C_o^T), X = C_v D_ov + C_o D_oo, as two low-rank factor blocks of the point tables)."""
    from scripts.train_w64_exchange_grid import evaluate_frame
    e, force, xi, frozen = evaluate_frame(model, t)
    f_leaf, xi_leaf = force.detach().requires_grad_(True), xi.detach().requires_grad_(True)
    loss_t, diag = x_loss(f_leaf, xi_leaf, e, t, w)
    # cotangents: dL/dF (Ha/bohr) and dL/d(V C_occ) = C_v D_ov + C_o D_oo (Ha)
    c_f, cvd = torch.autograd.grad(loss_t, (f_leaf, xi_leaf))
    loss = float(loss_t)
    total = [torch.zeros_like(q) for q in params]
    plus0 = math.sqrt(2.0) * t["c_o"]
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
    x_ao = cvd @ t["c_o"].mT
    unorm = float(torch.linalg.norm(x_ao + x_ao.mT))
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
        scale = 0.5 * unorm / (2.0 * a.fd_step_p)
        for acc, gp, gm in zip(total, *grads):
            if gp is not None:
                acc.add_(scale * (gp - gm))
    return loss, total, diag


def load_state(controller, path, *, skip_backbone):
    state = torch.load(path, map_location="cuda", weights_only=False)
    state = state.get("controller_state", state)
    own = controller.state_dict()
    kept = {k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)
            and not (skip_backbone and k.startswith("backbone."))}
    controller.load_state_dict(kept, strict=False)
    return dict(init=str(path), loaded=len(kept), skipped=len(state) - len(kept), skip_backbone=skip_backbone)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--records", type=Path, nargs="+", required=True, help="PBEh(40) record dirs (searched recursively)")
    p.add_argument("--exclude", type=Path, default=None, help="file of record names (stems) never loaded (test frames)")
    p.add_argument("--valid-fraction", type=float, default=0.1, help="crc32 hold-out of the record names")
    p.add_argument("--eval-frames", type=int, default=24)
    p.add_argument("--init-xc", type=Path, default=None, help="XC grid checkpoint (heads; trunk with --trunk-from xc)")
    p.add_argument("--init-x", type=Path, default=None, help="exchange chart checkpoint (heads; trunk with --trunk-from x)")
    p.add_argument("--trunk-from", choices=("xc", "x"), default="x")
    p.add_argument("--loss", choices=tuple(WEIGHTS), default="m2oo")
    p.add_argument("--oo-weights", type=float, nargs=2, default=None, metavar=("XC", "X"),
                   help="override the loss's OO weights (per mHa^2; m2oo is 0.0512 = 0.1 OV)")
    p.add_argument("--ov-gap-weights", type=Path, default=None,
                   help="npz of record stem -> mo_energy: weight both OV blocks by 1 / (e_a - e_i) (mean square 1)")
    p.add_argument("--pulay-force", action="store_true",
                   help="train the force the SCF uses: fixed-P force plus the Pulay term of each grid's OO error")
    p.add_argument("--xc-rule", type=int, nargs=3, default=[12, 5, 146], metavar=("O", "H", "ANGULAR"))
    p.add_argument("--xc-drops", type=int, nargs=2, default=[3, 1], metavar=("O", "H"))
    p.add_argument("--x-rule", type=int, nargs=3, default=[8, 4, 50], metavar=("O", "H", "ANGULAR"))
    p.add_argument("--x-drops", type=int, nargs=2, default=[2, 1], metavar=("O", "H"))
    p.add_argument("--tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--width", type=float, default=0.25)
    p.add_argument("--pair-cutoff", type=float, default=8.0)
    p.add_argument("--xc-ao-threshold", type=float, default=1e-7)
    p.add_argument("--gemm", choices=["fp64", "fp32"], default="fp64", help="semilocal tile GEMMs")
    p.add_argument("--fd-step-r", type=float, default=1e-3)
    p.add_argument("--fd-step-p", type=float, default=1e-3)
    p.add_argument("--joint-fd", type=int, default=1, help="semilocal: one central pair along (dR, dP)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr-trunk", type=float, default=1e-4)
    p.add_argument("--lr-xc", type=float, default=2e-4)
    p.add_argument("--lr-x", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=100, help="linear learning-rate warmup (updates), as M1")
    p.add_argument("--trunk-freeze-steps", type=int, default=0,
                   help="heads only for the first N updates (the trunk then warms up over --warmup updates); a "
                        "negative value freezes the trunk throughout")
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--cache-frames", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from OUTPUT/last.pt")
    p.add_argument("--wall-limit-hours", type=float, default=None)
    p.add_argument("--dry-run", action="store_true", help="build, one evaluation frame and one timed update, then exit")
    a = p.parse_args()
    started = time.perf_counter()
    import scripts.m2_grid_model as recipe
    from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
    from scripts.periodic_point_exchange import exchange_options
    from scripts.train_w64_exchange_grid import PointExchangeModel, evaluate_frame, load_frame
    from scripts.train_w64_xc_tiled import base_pass, component_record_tensors
    from scripts.w64_tiled_xc import PeriodicTiledXC, TiledPeriodicOptions
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    w = {k: dict(v) for k, v in WEIGHTS[a.loss].items()}
    if a.oo_weights is not None:
        w["xc"]["oo"], w["x"]["oo"] = a.oo_weights

    excluded = set()
    if a.exclude is not None:
        excluded = {line.strip().removesuffix(".npz") for line in a.exclude.read_text().splitlines() if line.strip()}
    every = max(2, round(1.0 / a.valid_fraction))

    def split():
        """crc32 hold-out of the record names; rescanned every epoch (records may still be arriving)."""
        files = sorted({f.resolve() for d in a.records for f in d.rglob("*.npz")
                        if not f.name.endswith(".tmp.npz") and f.stem not in excluded}, key=lambda f: f.name)
        held = [zlib.crc32(f.name.encode()) % every == 0 for f in files]
        return [f for f, h in zip(files, held) if not h], [f for f, h in zip(files, held) if h]

    train, valid = split()
    valid = valid[:a.eval_frames]
    with np.load(train[0]) as z:
        first = {k: np.asarray(z[k]) for k in ("atomic_numbers", "positions_angstrom", "cell_angstrom")}
    first["cell_bohr"] = first["cell_angstrom"] / BOHR_ANG
    first["basis_id"] = np.asarray("gth-dzvp")

    def namespace(tag, rule, drops):
        return argparse.Namespace(output=a.output / "build" / tag, architecture_config=a.architecture_config,
                                  pseudo=a.pseudo, equiformer_root=a.equiformer_root, lab_frame=1,
                                  trunk_cutoff_angstrom=None, oxygen_shells=rule[0], hydrogen_shells=rule[1],
                                  angular=rule[2], saturation_margin=2.2, local_training_tile=256,
                                  becke_inner_bohr=10.0, becke_outer_bohr=6.0 / BOHR_ANG,
                                  oxygen_inner_drop=drops[0], hydrogen_inner_drop=drops[1])

    _, cxc, fxc, payload_xc = recipe.build(first, namespace("xc", a.xc_rule, a.xc_drops))
    _, cx, fx, payload_x = recipe.build(first, namespace("x", a.x_rule, a.x_drops))
    inits = []
    # trunk source first, then the other controller's heads (its own trunk skipped)
    if a.trunk_from == "xc":
        if a.init_xc is not None:
            inits.append(load_state(cxc, a.init_xc, skip_backbone=False))
        cx.backbone = cxc.backbone
        if a.init_x is not None:
            inits.append(load_state(cx, a.init_x, skip_backbone=True))
    else:
        if a.init_x is not None:
            inits.append(load_state(cx, a.init_x, skip_backbone=False))
        cxc.backbone = cx.backbone
        if a.init_xc is not None:
            inits.append(load_state(cxc, a.init_xc, skip_backbone=True))
    assert cx.backbone is cxc.backbone
    trunk = [q for n, q in cxc.named_parameters() if n.startswith("backbone.") and q.requires_grad]
    heads_xc = [q for n, q in cxc.named_parameters() if not n.startswith("backbone.") and q.requires_grad]
    heads_x = [q for n, q in cx.named_parameters() if not n.startswith("backbone.") and q.requires_grad]
    backbone_ids = [{id(q) for n, q in c.named_parameters() if n.startswith("backbone.")} for c in (cxc, cx)]
    if not trunk or backbone_ids[0] != backbone_ids[1]:
        raise RuntimeError("the two controllers do not share one trunk")
    params_xc, params_x = trunk + heads_xc, trunk + heads_x
    tiled_xc = PeriodicTiledXC(fxc, TiledPeriodicOptions(
        ao_threshold=a.xc_ao_threshold, gemm_dtype=torch.float64 if a.gemm == "fp64" else torch.float32),
        integrand="pbeh40-semilocal")
    tiled_x = PeriodicTiledXC(fx, TiledPeriodicOptions(ao_threshold=1e-8))
    model_x = PointExchangeModel(tiled_x, exchange_options(width=a.width, pair_cutoff=a.pair_cutoff,
                                                           reference_threshold=0.0), a.pair_cutoff)
    k0_engine = PeriodicPairRIK0(a.tables, first["atomic_numbers"], fit_cutoff=10.0, gemm_dtype=torch.float32)
    dev = fxc.cell.device
    cache = OrderedDict()
    mo_energies = np.load(a.ov_gap_weights) if a.ov_gap_weights is not None else None

    def frame(path):
        key = str(path)
        if key not in cache:
            t_xc, cell = component_record_tensors(path, "semilocal", "cpu")
            t_x = load_frame(path, k0_engine, a.pseudo, dev, {})
            if mo_energies is not None:
                gw = gap_weights(mo_energies[path.stem], t_x["c_o"].shape[1], t_x["c_v"].shape[1])
                t_x["gw"], t_xc["gw"] = gw.to(dev), gw
            if a.pulay_force:
                t_x["ipovlp"], t_x["ao_atom"] = overlap_derivatives(path, a.pseudo)
                t_xc["ipovlp"], t_xc["ao_atom"] = t_x["ipovlp"], t_x["ao_atom"]
            cache[key] = (t_xc, cell, {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in t_x.items()})
            if len(cache) > a.cache_frames:
                cache.popitem(last=False)
        cache.move_to_end(key)
        t_xc, cell, t_x = cache[key]
        to = lambda t: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()}  # noqa: E731
        return to(t_xc), cell.to(dev), to(t_x)

    optimizer = torch.optim.Adam([dict(params=trunk, lr=a.lr_trunk), dict(params=heads_xc, lr=a.lr_xc),
                                  dict(params=heads_x, lr=a.lr_x)])
    def cosine(s):
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / max(a.steps, 1)))

    def trunk_active(s):
        return a.trunk_freeze_steps >= 0 and s >= a.trunk_freeze_steps

    def head_rate(s):
        return min(1.0, (s + 1) / max(a.warmup, 1)) * cosine(s)

    def trunk_rate(s):
        return min(1.0, (s - a.trunk_freeze_steps + 1) / max(a.warmup, 1)) * cosine(s) if trunk_active(s) else 0.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [trunk_rate, head_rate, head_rate])
    a.output.mkdir(parents=True, exist_ok=True)
    log = (a.output / "metrics.jsonl").open("a")

    def write(row):
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    def evaluate(step, frames):
        tick = time.perf_counter()
        rows = []
        for f in frames:
            t_xc, cell, t_x = frame(f)
            _, force, operator, _, _ = base_pass(tiled_xc, cell, t_xc)
            lxc, dxc = xc_loss(force, operator, t_xc, w["xc"])
            e, fx_, xi, _ = evaluate_frame(model_x, t_x)
            lx, dx = x_loss(fx_, xi, e, t_x, w["x"])
            rows.append(dict(xc_loss=float(lxc), x_loss=float(lx), **{f"xc_{k}": v for k, v in dxc.items()},
                             **{f"x_{k}": v for k, v in dx.items()}))
            log.write(json.dumps(dict(event="evaluation_frame", step=step, file=f.name, **rows[-1])) + "\n")
            torch.cuda.empty_cache()
        out = {k: float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in rows[0] if "rmse" in k}
        out.update(xc_loss=float(np.mean([r["xc_loss"] for r in rows])), x_loss=float(np.mean([r["x_loss"] for r in rows])))
        out["loss"] = out["xc_loss"] + out["x_loss"]
        out["x_energy_error_mha_per_atom_sd"] = float(np.std([r["x_energy_error_mha"] / 192 for r in rows]))
        write(dict(event="evaluation", step=step, frames=len(rows), seconds=time.perf_counter() - tick, **out))
        return out

    def state_of(step, validation):
        return dict(step=step, controller_state_xc=cxc.state_dict(), controller_state_x=cx.state_dict(),
                    rule_xc=payload_xc, rule_x=payload_x, args={k: str(v) if isinstance(v, Path) else v
                                                                for k, v in vars(a).items()}, validation=validation)

    best, order, first_step = None, [], 1
    if a.resume and (a.output / "last.pt").exists():
        saved = torch.load(a.output / "last.pt", map_location="cuda", weights_only=False)
        cxc.load_state_dict(saved["controller_state_xc"])
        cx.load_state_dict(saved["controller_state_x"])
        assert cx.backbone is cxc.backbone
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        # the epoch's remaining frames by name (a run moved between machines keeps its order with the local paths)
        by_name = {f.name: f for f in train}
        best, order = saved["best"], [by_name[Path(f).name] for f in saved["order"] if Path(f).name in by_name]
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())      # map_location moved it to the GPU
        first_step = int(saved["step"]) + 1
        write(dict(event="resume", step=int(saved["step"]), best=best))
    else:
        write(dict(event="setup", loss=a.loss, weights=w, trunk_from=a.trunk_from, inits=inits,
                   rule_xc=payload_xc["name"], rule_x=payload_x["name"], train=len(train), validation=len(valid),
                   excluded=len(excluded), trunk_parameters=sum(q.numel() for q in trunk),
                   xc_head_parameters=sum(q.numel() for q in heads_xc), x_head_parameters=sum(q.numel() for q in heads_x)))
        if not a.dry_run:
            evaluate(0, valid)

    def save(step, validation):
        state = state_of(step, validation)
        torch.save(dict(state, optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                        best=best, order=[str(f) for f in order], python_rng=random.getstate(),
                        torch_rng=torch.get_rng_state()), a.output / "last.pt.tmp")
        os.replace(a.output / "last.pt.tmp", a.output / "last.pt")
        return state

    for step in range(first_step, a.steps + 1):
        if a.wall_limit_hours is not None and time.perf_counter() - started > 3600.0 * a.wall_limit_hours:
            save(step - 1, None)
            write(dict(event="wall_limit", step=step - 1))
            return
        if not order:
            train = split()[0]
            order = random.sample(train, len(train))
            write(dict(event="epoch", step=step, train=len(train)))
        f = order.pop()
        tick = time.perf_counter()
        try:
            t_xc, cell, t_x = frame(f)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            write(dict(event="skip_frame", step=step, file=f.name, error=f"{type(exc).__name__}: {exc}"))
            continue
        # a frozen trunk takes no parameter gradient (the FD passes then stop at its features)
        frozen = not trunk_active(step - 1)
        active_xc, active_x = (heads_xc, heads_x) if frozen else (params_xc, params_x)
        lxc, gxc, dxc = xc_step(tiled_xc, cell, t_xc, active_xc, w["xc"], a)
        t_mid = time.perf_counter()
        lx, gx, dx = x_step(model_x, t_x, active_x, w["x"], a)
        grads = {}
        for q, g in list(zip(active_xc, gxc)) + list(zip(active_x, gx)):
            if g is not None:
                grads[id(q)] = g if id(q) not in grads else grads[id(q)] + g
        all_params = trunk + heads_xc + heads_x
        for q in all_params:
            q.grad = grads.get(id(q))
        finite = all(torch.isfinite(q.grad).all() for q in all_params if q.grad is not None)
        norm = float(torch.nn.utils.clip_grad_norm_(all_params, a.clip)) if finite else float("nan")
        if finite:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        write(dict(event="update", step=step, file=f.name, loss=lxc + lx, xc_loss=lxc, x_loss=lx, grad_norm=norm,
                   seconds=time.perf_counter() - tick, xc_seconds=t_mid - tick, x_seconds=time.perf_counter() - t_mid,
                   **{f"xc_{k}": v for k, v in dxc.items()}, **{f"x_{k}": v for k, v in dx.items()}))
        if a.dry_run:
            evaluate(step, valid[:1])
            write(dict(event="dry_run", gpu_peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
            return
        if step % a.eval_every == 0 or step == a.steps:
            result = evaluate(step, valid)
            improved = best is None or result["loss"] < best
            if improved:
                best = result["loss"]
            state = save(step, result)
            if improved:
                torch.save(state, a.output / "best.pt")
                torch.save(dict(controller_state=state["controller_state_xc"], rule=payload_xc, step=step),
                           a.output / "best_xc.pt")
                torch.save(dict(controller_state=state["controller_state_x"], rule=payload_x, step=step),
                           a.output / "best_x.pt")
    write(dict(event="complete", step=a.steps, best=best))


if __name__ == "__main__":
    main()
