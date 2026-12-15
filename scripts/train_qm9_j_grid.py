#!/usr/bin/env python3
"""Learned J grid: a second grid controller for the parameter-free Gaussian-cell Hartree.

The accepted model's cell J lives on the learned B97 grid, which was placed for the XC integrand: as a
Coulomb quadrature it is the dominant J error (parameter-free 22.7 meV/A on QM9; standard Becke grids of
3.3x / 7x its points reach 8.8 / 5.2).  Here a second HubSpokeGridController on the shared, frozen Equiformer
trunk (B97 architecture, initialized from the B97 CDF heads; template "b97" = the B97 rule and point count,
"kchart" = the K chart's 12/5-shell x 50 Lebedev rule) is trained so that the cell J on its points matches the
exact deformation-J target.  The cell J stays parameter-free; only the J grid's CDF heads learn.

Loss: the J operator blocks in the teacher MO basis (0.1 OO + OV + VV, /0.6 mHa) and, with --force-loss, the
teacher-constrained J force (/50 meV/A).  The force term needs second geometry derivatives of the cell kernel:
_CellQuadraticFn / _CellGradientFn give them row-blocked (Hessian-vector products) in O(chunk x points) memory.
Runtime: scripts.check_qm9_cs_linear_runtime.configure with MLES_J_GRID=<best.pt> (MLES_ML_J=0: no ML-J).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
try:
    from gpu4pyscf import dft as _gpu  # noqa: F401  (load before torch: shared cuSOLVER)
except ImportError:
    pass
import torch


def build(checkpoint, template="b97", shell_plan=None):
    from scripts.check_qm9_cs_dense_scf import load_model
    model = load_model(checkpoint)
    for module in model.modules().values():
        module.requires_grad_(False)
    model.trunk.eval()
    j_master = model.new_j_grid_master(template, shell_plan)
    for name, parameter in j_master.named_parameters():
        parameter.requires_grad_(not name.startswith("backbone."))
    model.j_grid_master = j_master
    return model, j_master


def j_grid(model, j_master, row, positions, shared):
    """Live prepared J grid (dense AO) from the J controller on the shared trunk features."""
    from torch.func import functional_call
    from scripts.qm9_cs_ml_j import _GridPreparation
    _, _, (grid, _) = model.j_topology(row)
    params = {"grid.controller." + n: v for n, v in j_master.named_parameters() if not n.startswith("backbone.")}
    return functional_call(_GridPreparation(grid.grid), params, (positions, shared[0]), strict=False)


def _kernel(disp, left, right):
    """erf(kappa R)/R with both where-branches finite to second order in FP32: the shared kernel's 1/R^3 overflows
    at R=0 and its series overflows (x^6) for the zero-weight points' tiny cells, and inf * 0 = NaN in backward."""
    import math
    squared = disp.square().sum(-1)
    kappa = (2.0 * (left.square()[:, None] + right.square()[None, :])).rsqrt()
    x2 = kappa.square() * squared
    small = x2 < 1.0e-6
    x2 = torch.where(small, x2, torch.zeros_like(x2))
    series = (2.0 / math.sqrt(math.pi)) * kappa * (1.0 + x2 * (-1.0 / 3.0 + x2 * (0.1 - x2 / 42.0)))
    distance = torch.where(small, torch.ones_like(squared), squared).sqrt()
    return torch.where(small, series, torch.special.erf(kappa * distance) / distance)


def _block_energy(inputs, rows):
    q, coords, sigma = inputs
    return 0.5 * (q[rows] @ _kernel(coords[rows, None, :] - coords[None, :, :], sigma[rows], sigma) @ q)


def _blocks(n, chunk):
    return (slice(start, start + chunk) for start in range(0, n, chunk))


class _CellGradientFn(torch.autograd.Function):
    """(dE/dq, dE/dx, dE/dsigma) of E = 1/2 q^T V(x, sigma) q, row-blocked; backward is a row-blocked
    Hessian-vector product, so a loss on the J force reaches the grid without an N^2 graph."""

    @staticmethod
    def forward(ctx, q, coords, sigma, chunk):
        ctx.chunk = chunk
        ctx.save_for_backward(q, coords, sigma)
        inputs = [v.detach().float().requires_grad_(True) for v in (q, coords, sigma)]
        total = [torch.zeros_like(v) for v in inputs]
        with torch.enable_grad():
            for rows in _blocks(q.shape[0], chunk):
                for acc, g in zip(total, torch.autograd.grad(_block_energy(inputs, rows), inputs)):
                    acc += g
        return tuple(g.to(v.dtype) for g, v in zip(total, (q, coords, sigma)))

    @staticmethod
    def backward(ctx, *cotangents):
        q, coords, sigma = ctx.saved_tensors
        inputs = [v.detach().float().requires_grad_(True) for v in (q, coords, sigma)]
        u = [(c if c is not None else torch.zeros_like(v)).detach().float() for c, v in zip(cotangents, inputs)]
        total = [torch.zeros_like(v) for v in inputs]
        with torch.enable_grad():
            for rows in _blocks(q.shape[0], ctx.chunk):
                grads = torch.autograd.grad(_block_energy(inputs, rows), inputs, create_graph=True)
                pairing = sum((g * w).sum() for g, w in zip(grads, u))
                for acc, h in zip(total, torch.autograd.grad(pairing, inputs)):
                    acc += h
        return (*(h.to(v.dtype) for h, v in zip(total, (q, coords, sigma))), None)


# --------------------------------------------------------------------------- analytic row kernels
# E = 1/2 sum_ij q_i q_j K_ij,  K = erf(kappa R)/R,  kappa = (2 (s_i^2 + s_j^2))^-1/2.  With y = R^2:
#   K_kappa = 2/sqrt(pi) exp(-kappa^2 y),  K_y = (kappa K_kappa - K) / (2y),  K_yy = (-kappa^3 K_kappa - 3 K_y) / (2y),
#   dK_y/dkappa = -kappa^2 K_kappa,  dK_kappa/dy = -kappa^2 K_kappa,  dK_kappa/dkappa = -2 kappa y K_kappa,
#   dkappa/ds_i = -2 s_i kappa^3;  K, K_y, K_yy as series in x = kappa^2 y below x = 1/4 (no FP32 cancellation).
# The gradient of row i needs only its own sums over all j (the pair kernel is symmetric), and so does the
# Hessian-vector product: both are fused row reductions (torch.compile), no autograd graph.
_ANALYTIC = os.environ.get("MLES_CELL_ANALYTIC", "1") == "1"
_SERIES_X = 0.25


def _pair_terms(ci, si, c, s):
    import math
    d = ci[:, None, :] - c[None, :, :]                                        # [B,N,3]
    y = (d * d).sum(-1)
    k2 = 0.5 / (si.square()[:, None] + s.square()[None, :])
    kap = k2.sqrt()
    x = k2 * y
    kk = (2.0 / math.sqrt(math.pi)) * torch.exp(-x)
    pre = (2.0 / math.sqrt(math.pi)) * kap
    small = x < _SERIES_X
    xs = torch.where(small, x, torch.zeros_like(x))
    k_s = pre * (1.0 + xs * (-1.0 / 3.0 + xs * (0.1 + xs * (-1.0 / 42.0 + xs * (1.0 / 216.0 + xs * (
        -1.0 / 1320.0 + xs / 9360.0))))))
    ky_s = pre * k2 * (-1.0 / 3.0 + xs * (0.2 + xs * (-1.0 / 14.0 + xs * (1.0 / 54.0 + xs * (
        -1.0 / 264.0 + xs / 1560.0)))))
    kyy_s = pre * k2 * k2 * (0.2 + xs * (-1.0 / 7.0 + xs * (1.0 / 18.0 + xs * (-1.0 / 66.0 + xs / 312.0))))
    yl = torch.where(small, torch.ones_like(y), y)
    r = yl.sqrt()
    k_l = torch.special.erf(kap * r) / r
    ky_l = (kap * kk - k_l) / (2.0 * yl)
    kyy_l = (-kap * k2 * kk - 3.0 * ky_l) / (2.0 * yl)
    return (d, y, kap, k2, kk, torch.where(small, k_s, k_l), torch.where(small, ky_s, ky_l),
            torch.where(small, kyy_s, kyy_l))


def _rows_gradient(qi, ci, si, q, c, s):
    """(dE/dq, dE/dx, dE/ds) of the rows (qi, ci, si) against all points (q, c, s)."""
    d, y, kap, k2, kk, k, ky, _ = _pair_terms(ci, si, c, s)
    gq = k @ q
    gx = qi[:, None] * ((2.0 * ky * q[None, :])[..., None] * d).sum(1)
    gs = -2.0 * si * qi * ((kk * kap * k2) @ q)
    return gq, gx, gs


def _rows_hvp(qi, ci, si, uqi, uci, usi, q, c, s, uq, uc, us):
    """Hessian of E times (uq, uc, us), rows (qi, ...) against all points."""
    d, y, kap, k2, kk, k, ky, kyy = _pair_terms(ci, si, c, s)
    dx = uci[:, None, :] - uc[None, :, :]
    dy = 2.0 * (d * dx).sum(-1)
    k3 = kap * k2
    dkap = -2.0 * k3 * (si[:, None] * usi[:, None] + s[None, :] * us[None, :])
    dk = ky * dy + kk * dkap
    da = 2.0 * kyy * dy - 2.0 * k2 * kk * dkap
    dkk = -k2 * kk * dy - 2.0 * kap * y * kk * dkap
    qq = qi[:, None] * q[None, :]
    mixed = uqi[:, None] * q[None, :] + qi[:, None] * uq[None, :]
    hq = k @ uq + (dk * q[None, :]).sum(1)
    a = 2.0 * ky
    hx = ((mixed * a + qq * da)[..., None] * d + (qq * a)[..., None] * dx).sum(1)
    hs = (-2.0 * usi * qi * ((kk * k3) @ q)
          - 2.0 * si * (mixed * kk * k3 + qq * (dkk * k3 + kk * 3.0 * k2 * dkap)).sum(1))
    return hq, hx, hs


_COMPILED = {}


def _compiled(fn):
    if fn.__name__ not in _COMPILED:
        _COMPILED[fn.__name__] = (torch.compile(fn, dynamic=True)
                                  if os.environ.get("MLES_CELL_COMPILE", "1") == "1" else fn)
    return _COMPILED[fn.__name__]


def _analytic_gradient(q, coords, sigma, chunk):
    out = [torch.empty_like(v) for v in (q, coords, sigma)]
    fn = _compiled(_rows_gradient)
    for rows in _blocks(q.shape[0], chunk):
        for o, g in zip(out, fn(q[rows], coords[rows], sigma[rows], q, coords, sigma)):
            o[rows] = g
    return out


def _analytic_hvp(q, coords, sigma, u, chunk):
    out = [torch.empty_like(v) for v in (q, coords, sigma)]
    fn = _compiled(_rows_hvp)
    for rows in _blocks(q.shape[0], chunk):
        for o, g in zip(out, fn(q[rows], coords[rows], sigma[rows], *(v[rows] for v in u), q, coords, sigma, *u)):
            o[rows] = g
    return out


# MLES_CELL_LINEAR_GRADIENT=1: the energy and its first derivatives (the J force and the operator's charges) by the
# linear-scaling cell Hartree (scripts/qm9_cell_j_linear.py: exact range split, tiled near field, B-spline mesh far
# field; ~1e-7 relative of the dense kernel, first order in the geometry); the Hessian-vector product of the force
# loss stays the dense analytic one (_rows_hvp), so the double-backward path is unchanged.
_LINEAR_GRADIENT = os.environ.get("MLES_CELL_LINEAR_GRADIENT", "0") == "1"


def _linear_plan(coords, sigma):
    """MLES_CELL_LINEAR_MESH=float64 (default): FP64 far-field mesh.  The J operator's charges V q enter the operator
    error, which is ~1e-4 of the operator: the FP32 mesh (~1.5e-6 relative on V q) would show in the block errors."""
    from scripts.qm9_cell_j_linear import LinearCellConfig, LinearCellPlan
    mesh = getattr(torch, os.environ.get("MLES_CELL_LINEAR_MESH", "float64"))
    return LinearCellPlan(coords.detach(), sigma.detach(), None, LinearCellConfig(mesh_dtype=mesh))


def _linear_gradient(q, plan):
    """(dE/dq, dE/dx, dE/ds) of E = 1/2 q^T V q by the linear plan: V q and 1/2 d(q^T V q)/d(x, s)."""
    gq = plan.apply(q.double()).to(q.dtype)
    gx, gs = plan.geometry(q.detach(), q.detach())
    return gq, (0.5 * gx).to(q.dtype), (0.5 * gs).to(q.dtype)


class _CellGradientAnalyticFn(torch.autograd.Function):
    """_CellGradientFn with the analytic row kernels (same values and Hessian-vector products); ``plan`` (a
    LinearCellPlan of these coordinates and widths) takes the gradient itself, the HVP stays analytic and dense."""

    @staticmethod
    def forward(ctx, q, coords, sigma, chunk, plan=None):
        ctx.chunk = chunk
        ctx.save_for_backward(q, coords, sigma)
        inputs = [v.detach().float().contiguous() for v in (q, coords, sigma)]
        with torch.no_grad():
            total = _linear_gradient(inputs[0], plan) if plan is not None else _analytic_gradient(*inputs, chunk)
        return tuple(g.to(v.dtype) for g, v in zip(total, (q, coords, sigma)))

    @staticmethod
    def backward(ctx, *cotangents):
        q, coords, sigma = ctx.saved_tensors
        inputs = [v.detach().float().contiguous() for v in (q, coords, sigma)]
        u = [(c if c is not None else torch.zeros_like(v)).detach().float().contiguous()
             for c, v in zip(cotangents, inputs)]
        with torch.no_grad():
            total = _analytic_hvp(*inputs, u, ctx.chunk)
        return (*(h.to(v.dtype) for h, v in zip(total, (q, coords, sigma))), None, None)


class _CellQuadraticFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, coords, sigma, chunk):
        ctx.chunk = chunk
        ctx.save_for_backward(q, coords, sigma)
        inputs = [v.detach().float() for v in (q, coords, sigma)]
        ctx.analytic_chunk = int(os.environ.get("MLES_CELL_CHUNK", "2048"))
        ctx.plan = None
        with torch.no_grad():
            if _ANALYTIC and _LINEAR_GRADIENT:
                ctx.plan = _linear_plan(inputs[1], inputs[2])
                gq = ctx.plan.apply(inputs[0].double())
                return (0.5 * (inputs[0].double() * gq).sum()).to(q.dtype)
            if _ANALYTIC:
                gq = _analytic_gradient(*(v.contiguous() for v in inputs), ctx.analytic_chunk)[0]
                return (0.5 * (inputs[0] * gq).sum()).to(q.dtype)
            return sum(_block_energy(inputs, rows) for rows in _blocks(q.shape[0], chunk)).to(q.dtype)

    @staticmethod
    def backward(ctx, grad):
        q, coords, sigma = ctx.saved_tensors
        if _ANALYTIC:
            return (*(grad * g for g in _CellGradientAnalyticFn.apply(q, coords, sigma, ctx.analytic_chunk,
                                                                      ctx.plan)), None)
        return (*(grad * g for g in _CellGradientFn.apply(q, coords, sigma, ctx.chunk)), None)


def twice_differentiable_quadratic(q, coords, sigma, chunk=512):
    """1/2 q^T V q with derivatives of every order in q and the geometry, in O(chunk N) memory
    (the runtime kernels are first order in the geometry; a force loss needs the second)."""
    return _CellQuadraticFn.apply(q, coords, sigma, chunk)


def cell_energy(cell, base, prepared, delta, overlap, charge, twice=False):
    import torch
    from scripts.qm9_gaussian_cell_j import cell_apply
    coords, w = prepared.coordinates[0].double(), prepared.grid_weights[0].double()
    ao = prepared.ao[0].double()
    if charge == "ao":
        s_grid = ao.mT @ (w[:, None] * ao)
        error = s_grid - overlap
        delta = delta - torch.diag_embed((delta * error).sum(-1) / s_grid.diagonal())
    q = w * ((ao @ delta) * ao).sum(-1)
    sigma = w.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base
    if twice:
        return twice_differentiable_quadratic(q, coords, sigma)
    return 0.5 * (q * cell_apply(q, coords, sigma, cell)).sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cosine", action="store_true", help="cosine decay of the learning rate to 5%% over --steps")
    p.add_argument("--charge", choices=["raw", "ao"], default="ao")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-molecules", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", type=Path, default=None, help="start from a saved J grid (best.pt / last.pt)")
    p.add_argument("--shell-plan", default=None,
                   help="J grid shell-subset plan on the b97 template, e.g. heavy0=26,heavy1=26 (default: the B97 plan)")
    p.add_argument("--template", choices=["b97", "kchart"], default="b97",
                   help="J grid rule: the B97 one or the K chart's 12/5-shell x 50 Lebedev rule (~1/3 the points)")
    p.add_argument("--force-loss", action="store_true",
                   help="train on the teacher-constrained J force as well (second geometry derivatives)")
    a = p.parse_args()
    from model.integrals.one_electron import overlap_of_positions
    from scripts.qm9_gaussian_cell_j import GaussianCellJ
    from scripts.qm9_cs_contract import teacher_errors
    from scripts.train_qm9_cs import Pool, Records
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    model, j_master = build(a.checkpoint, a.template, a.shell_plan)
    if a.init is not None:
        j_master.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["j_master"], strict=False)
    cell = GaussianCellJ(0.0, 1.0, points="b97", chunk=2048, linear_min_points=10 ** 9)
    base = float(model.config["width_scale"]) * cell.width_scale
    trainable = [q for n, q in j_master.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.Adam(trainable, lr=a.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.steps, eta_min=0.05 * a.lr)
                 if a.cosine else None)
    records = Records(use_extension=False)
    train_ids, valid_ids = records.available("train"), records.available("validation")[:a.eval_molecules]
    print(json.dumps(dict(qm9_train=len(train_ids))), flush=True)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    log = (a.output / "metrics.jsonl").open("a")
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    cache = {}

    def sample(item):
        rec = records.load(item)
        t, row = rec["teacher"], rec["row"]
        return rec, t, row, T(np.asarray(t["positions_ang"]) / 0.529177210903)

    def evaluate(step):
        result: dict = dict(event="evaluation", step=step)
        for name, items in [("qm9", valid_ids)]:
            values, ppa = evaluate_set(items)
            prefix = "" if name == "qm9" else f"{name}_"
            result.update({f"{prefix}{k}": v for k, v in values.items()})
            result[f"{prefix}points_per_atom"] = ppa
            torch.cuda.empty_cache()
        log.write(json.dumps(result) + "\n"); log.flush()
        print(json.dumps(result), flush=True)
        return result

    def evaluate_set(items):
        pool, points = Pool(), []
        for cid in items:
            rec, t, row, r0 = sample(cid)
            r = r0.clone().requires_grad_(True)
            pmat = T(t["p_alpha"] + t["p_beta"]).requires_grad_(True)
            owner = torch.as_tensor(rec["owner"], dtype=torch.long, device=dev)
            with torch.enable_grad():
                shared = model.features(row, r)
                prepared = j_grid(model, j_master, row, r, shared)
                points.append(prepared.coordinates.shape[1] / len(row["numbers"]))
                live_s = overlap_of_positions(r[None], T(t["overlap"])[None], T(rec["ip"])[None], owner,
                                              len(row["numbers"]))[0]
                e = cell_energy(cell, base, prepared, pmat - T(rec["p0"]), live_s, a.charge)
                op, gr = torch.autograd.grad(e, (pmat, r))
            target_v, target_f = T(rec["target"]["j"][0]), T(rec["target"]["j"][1])
            pool.add("j", teacher_errors(0.5 * (op + op.mT) - target_v, -gr - target_f, t, rec["ip"], rec["owner"]))
        return {k: float(v) for k, v in pool.result().items()}, float(np.mean(points))

    best = None
    evaluate(0)
    for step in range(1, a.steps + 1):
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batch = [train_ids[i] for i in rng.choice(len(train_ids), a.batch, replace=False)]
        for cid in batch:
            rec, t, row, r = sample(cid)
            pmat = T(t["p_alpha"] + t["p_beta"]).requires_grad_(True)
            if a.force_loss:
                r = r.clone().requires_grad_(True)
            owner = torch.as_tensor(rec["owner"], dtype=torch.long, device=dev)
            with torch.set_grad_enabled(a.force_loss):
                shared = model.features(row, r)
            with torch.enable_grad():
                prepared = j_grid(model, j_master, row, r, shared)
                overlap = (overlap_of_positions(r[None], T(t["overlap"])[None], T(rec["ip"])[None], owner,
                                                len(row["numbers"]))[0] if a.force_loss else T(t["overlap"]))
                e = cell_energy(cell, base, prepared, pmat - T(rec["p0"]), overlap, a.charge, twice=a.force_loss)
                if a.force_loss:
                    op, gr = torch.autograd.grad(e, (pmat, r), create_graph=True)
                    errors = teacher_errors(0.5 * (op + op.mT) - T(rec["target"]["j"][0]),
                                            -gr - T(rec["target"]["j"][1]), t, rec["ip"], rec["owner"])
                    loss = (errors["force_mev_per_ang"] / 50.0).square().mean() + sum(
                        weight * (errors[key] / 0.6).square().mean()
                        for key, weight in (("oo_mha", .1), ("ov_mha", 1.), ("vv_mha", 1.)))
                else:
                    op, = torch.autograd.grad(e, pmat, create_graph=True)
                    op = 0.5 * (op + op.mT)
                    coeff = T(t["mo_coeff"]); occ = int(np.count_nonzero(np.asarray(t["mo_occ"]) > 1.5))
                    mo = coeff.mT @ (op - T(rec["target"]["j"][0])) @ coeff * 1000.0
                    loss = sum(weight * (block / 0.6).square().mean() for block, weight in (
                        (mo[:occ, :occ], 0.1), (mo[:occ, occ:], 1.0), (mo[occ:occ + 26, occ:occ + 26], 1.0)))
                if not torch.isfinite(loss):
                    print(json.dumps(dict(event="skip", step=step, molecule=str(cid))), flush=True)
                    continue
                (loss / len(batch)).backward()
            losses.append(float(loss.detach()))
        if not all(q.grad is None or torch.isfinite(q.grad).all() for q in trainable):
            print(json.dumps(dict(event="skip_update", step=step)), flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 100.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        log.write(json.dumps(dict(event="update", step=step, loss=float(np.mean(losses)),
                                  seconds=time.perf_counter() - tick)) + "\n")
        log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            result = evaluate(step)
            score = result["j_force_mev_per_ang"] + 100.0 * result["j_ov_mha"]
            state = dict(step=step, j_master={n: v.detach().cpu() for n, v in j_master.named_parameters()
                                              if not n.startswith("backbone.")},
                         args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, evaluation=result)
            torch.save(state, a.output / "last.pt")
            if best is None or score < best:
                best = score
                torch.save(state, a.output / "best.pt")


if __name__ == "__main__":
    main()
