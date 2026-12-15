#!/usr/bin/env python3
"""Controls A1 / A3 / B4 (organic model M1): the error of each learned quadrature -- the B97 XC grid, the THC
exchange (K) chart and the cell-J grid -- against its exact component at the teacher density, versus points per atom,
for standard grids, the same architecture at initialization (cold CDF heads = Treutler/M4 radial + Lebedev placement
inside the model's partition), a geometry-independent per-element grid (the trained heads fed per-element mean trunk
features: no geometry dependence, no angular deformation), the trained model, and the trained model resampled at other
grid sizes (family "resampled": the trained parameters on templates of other radial and Lebedev ranks, no refit).

Per molecule, component and grid (all at the teacher density and orbitals of the QM9 bank record):
  energy error      component energy at P_teacher minus the exact component energy (mHa);
  force error       fixed-density component force, accepted constrained convention (meV/A, RMS over atoms);
  Fock blocks       RMS of the component operator error in the teacher MO basis (OO / OV / low VV, mHa);
  excitations       first-order error of the teacher's TDA states S1, S2: d omega_n = <X_n| dA |X_n> with
                    dA = Fock part (dF_vv delta_ij - dF_oo delta_ab) + kernel part
                    (B97, J: 0.5 d2/du2 dE(P + 2 u S), S = sym(C_o X C_v^T); K: the one-sided TDA exchange form),
                    in meV.  It is the component's error in the electronic Hessian projected on the state.
References: B97 = GPU4PySCF NumInt of the wB97X-D semilocal part on the teacher grid (level 4, the training target);
K = exact weighted exchange (0.222 full + 0.778 erf(0.2 r)/r) of P - P0; J = exact Hartree of P - P0 (PySCF / GPU4PySCF
integrals; the bank operator and force targets are used for the operator and the force).
Standard J points are fixed in space (the weight derivative of a Becke grid is omitted): their force is a lower bound.

K execution (--k-execution): "dense" (default) evaluates the THC exchange with the dense AtomLocalDualTHCContext, whose
[atom pairs, points, points] FP32 coupling blocks and their autograd tape (~38 such tensors) grow as pairs x (points per
atom)^2: 19 GiB at 592 points per atom and ~60 GiB at 1100 for a 25-atom QM9 molecule (325 pairs); "linear" uses the
runtime's streamed THC (scripts/qm9_k_thc_linear.py, the same functional for T = I, which every cold chart and the
production model are; here on the full AO support) with O(chunk) memory.  --cold-k sets the cold chart sizes
(SHELLSxLEBEDEV, default the five of COLD_K); --k-becke-cutoff the K chart's Becke candidate radius (see its help).

Resampled family (--families resampled): every learned tensor of the grid controllers (B97 grid, exchange chart, J grid)
and of the trunk is a parameter whose shape does not depend on the grid template, and every buffer is built from the
template (the buffers of m1_joint_6k equal freshly built ones to 1e-13).  The trained CDF heads therefore define the
radial importance density along any Lebedev direction, which is sampled at the Chebyshev nodes of any number of shells
(Eq. (radial) of the paper).  A resampled grid is the architecture built at another size with the trained parameters
copied in: --resample LEBEDEVxHEAVYxH for the B97 and J grids (both on the B97 template, no shell-subset plan; at the
trained size 146x12x5 the B97 and J grids keep the model's own plans and reproduce the trained rows), --resample-k
SHELLSxLEBEDEV for the exchange chart (overlap-dual weights refitted on the new points as at runtime).  --nstates 0
skips the teacher TDA states and the excitation errors (force, energy and Fock blocks only).

Usage: controls_a1_grid_errors.py CKPT --j-grid J.pt --ids qm9_... | --test N --components b97 k j
       --output rows.jsonl [--cache DIR] [--families trained cold element_mean standard]
       [--k-execution dense|linear] [--cold-k 6x50 10x110 ...] [--k-becke-cutoff ANG]
       [--resample 26x6x3 146x12x5 ...] [--resample-k 4x38 6x50 ...] [--nstates 0]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

try:
    from gpu4pyscf import dft as _gpu  # noqa: F401   (before torch)
except ImportError:
    pass
import numpy as np
import torch

BOHR = 0.529177210903
HA_MEV = 27211.386245988
MEV_ANG = HA_MEV / BOHR

PYSCF_STANDARD = [   # (heavy radial, H radial, Lebedev order), Treutler-Becke, unpruned
    (15, 8, 26), (20, 10, 38), (25, 12, 50), (30, 15, 74), (40, 20, 110), (50, 25, 194), (75, 40, 302)]
NWCHEM_LEVELS = [0, 1, 2, 3, 5]
COLD_B97 = [   # (Lebedev order, heavy shells, H shells, shell plan)
    (26, 8, 4, "none"), (50, 8, 4, "none"), (86, 10, 5, "none"), (146, 12, 5, "model"), (194, 16, 8, "none"),
    (302, 24, 12, "none")]
COLD_K = [(3, 26), (4, 38), (6, 50), (8, 74), (10, 110)]
TRAINED_B97 = (146, 12, 5)          # the trained B97 / J template (Lebedev, heavy shells, H shells)
RESAMPLE = [(a, h, x) for a in (26, 50, 86, 146, 194, 302) for h, x in ((6, 3), (8, 4), (12, 5), (16, 7), (24, 10),
                                                                        (32, 14))]
RESAMPLE_K = COLD_K + [(12, 146), (14, 194)]


# ------------------------------------------------------------------------------------------------ teacher side
class Teacher:
    """GPU4PySCF wB97X-D at the bank orbitals: TDA states, reference semilocal XC, exact K / J."""

    def __init__(self, t, nstates, cache):
        import cupy as cp
        from gpu4pyscf import dft
        from model.integrals.one_electron import build_mol
        self.cp = cp
        self.mol = build_mol(tuple(int(z) for z in t["numbers"]), np.asarray(t["positions_ang"]) / BOHR, "def2-svpd")
        self.dm = np.asarray(t["p_alpha"]) + np.asarray(t["p_beta"])
        self.c = np.asarray(t["mo_coeff"])
        self.nocc = int((np.asarray(t["mo_occ"]) > 1.5).sum())
        mf = dft.RKS(self.mol, xc="wb97xd")
        mf.grids.level = 4
        mf.verbose = 0
        mf.grids.build()
        self.mf = mf
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff("wb97xd", spin=self.mol.spin)
        self.rsh = (float(omega), float(alpha), float(hyb))
        if nstates == 0:                    # no excited states: force, energy and Fock-block errors only
            self.omegas, self.x = np.zeros(0), np.zeros((0, self.nocc, self.c.shape[1] - self.nocc))
        elif cache is not None and cache.exists():
            d = np.load(cache)
            self.omegas, self.x = d["omegas"], d["x"]
        else:
            mf.mo_coeff = cp.asarray(self.c)
            mf.mo_occ = cp.asarray(np.asarray(t["mo_occ"]))
            mf.mo_energy = cp.asarray(np.asarray(t["mo_energy"]))
            mf.converged = True
            td = mf.TDA()
            td.nstates = nstates
            td.verbose = 0
            td.kernel()
            self.omegas = np.asarray(cp.asnumpy(cp.asarray(td.e)))
            xs = []
            for n in range(nstates):
                x = np.asarray(cp.asnumpy(cp.asarray(td.xy[n][0]))).reshape(self.nocc, -1)
                xs.append(x / np.linalg.norm(x))
            self.x = np.stack(xs)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, omegas=self.omegas, x=self.x)
        co, cv = self.c[:, :self.nocc], self.c[:, self.nocc:]
        self.transitions = [co @ x @ cv.T for x in self.x]                      # T_n = C_o X_n C_v^T
        self.symmetric = [0.5 * (tr + tr.T) for tr in self.transitions]

    def fock_part(self, operator_error):
        """sum_n <X_n| dF_vv - dF_oo |X_n> for an AO operator error (alpha Fock), Ha."""
        f = self.c.T @ operator_error @ self.c
        foo, fvv = f[:self.nocc, :self.nocc], f[self.nocc:, self.nocc:]
        return np.array([float((x * (x @ fvv)).sum() - (x * (foo @ x)).sum()) for x in self.x])

    def b97_grid(self, *, atom_grid=None, level=None, sg1=False):
        from gpu4pyscf import dft
        from pyscf.dft import gen_grid
        mf = dft.RKS(self.mol, xc="wb97xd")
        mf.verbose = 0
        if sg1:
            mf.grids.atom_grid = (50, 194)
            mf.grids.prune = gen_grid.sg1_prune
        elif atom_grid is not None:
            mf.grids.atom_grid = {self.mol.atom_symbol(i): (atom_grid[1] if self.mol.atom_symbol(i) == "H"
                                                            else atom_grid[0], atom_grid[2])
                                  for i in range(self.mol.natm)}
            mf.grids.prune = None
        else:
            mf.grids.level = level
        mf.grids.build()
        return mf

    def b97_evaluate(self, mf, h=1e-3):
        """Semilocal XC on a standard grid: (points, energy, operator, force, kernels per state)."""
        from gpu4pyscf.grad.rks import get_exc_full_response
        cp = self.cp
        ni, grids = mf._numint, mf.grids
        _, exc, vxc = ni.nr_rks(self.mol, grids, "wb97xd", cp.asarray(self.dm))
        gradient = cp.asnumpy(get_exc_full_response(ni, self.mol, grids, "wb97xd", cp.asarray(self.dm))[0])
        kernels = []
        for s in self.symmetric:
            plus = float(ni.nr_rks(self.mol, grids, "wb97xd", cp.asarray(self.dm + 2 * h * s))[1])
            minus = float(ni.nr_rks(self.mol, grids, "wb97xd", cp.asarray(self.dm - 2 * h * s))[1])
            kernels.append(0.5 * (plus + minus - 2 * float(exc)) / h ** 2)
        out = dict(points=int(len(grids.weights)), energy=float(exc), operator=np.asarray(cp.asnumpy(vxc)),
                   force=-gradient, kernels=np.asarray(kernels))
        cp.get_default_memory_pool().free_all_blocks()
        return out

    def k_weighted(self, dm, hermi):
        cp = self.cp
        omega, alpha, hyb = self.rsh
        full = cp.asnumpy(self.mf.get_k(self.mol, cp.asarray(dm), hermi=hermi))
        lr = cp.asnumpy(self.mf.get_k(self.mol, cp.asarray(dm), hermi=hermi, omega=omega))
        return hyb * np.asarray(full) + (alpha - hyb) * np.asarray(lr)

    def j_matrix(self, dm):
        cp = self.cp
        vj, _ = self.mf.get_jk(self.mol, cp.asarray(dm), hermi=1, with_k=False)
        return np.asarray(cp.asnumpy(vj))


# ------------------------------------------------------------------------------------------------ model side
def tensor(x, dev):
    return torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float64)


def element_mean_features(model, rows, dev):
    """Per-element mean of the trunk node features (shared[0]) over training geometries."""
    sums, counts = {}, {}
    with torch.no_grad():
        for row in rows:
            r = tensor(np.asarray(row["positions_ang"]) / BOHR, dev)
            shared = model.features(row, r)
            z = np.asarray(row["numbers"])
            for k, value in enumerate(shared[0]):
                v = value[0].double()
                for e in np.unique(z):
                    m = torch.as_tensor(z == e, device=dev)
                    sums.setdefault((k, int(e)), torch.zeros_like(v[0]))
                    sums[(k, int(e))] += v[m].sum(0)
                    counts[(k, int(e))] = counts.get((k, int(e)), 0) + int(m.sum())
    return {key: (sums[key] / counts[key]) for key in sums}


def override_features(shared, means, numbers):
    """shared with every atom's node features replaced by its element's mean (edges kept)."""
    out = []
    for k, value in enumerate(shared[0]):
        stacked = torch.stack([means[(k, int(z))] for z in numbers]).to(value)
        out.append(stacked[None])
    return (out, shared[1])


def b97_model(model, rec, teacher, dev, features=None):
    t = rec["teacher"]
    row = rec["row"]
    r = tensor(np.asarray(t["positions_ang"]) / BOHR, dev).requires_grad_(True)
    p = tensor(teacher.dm, dev).requires_grad_(True)
    p0 = tensor(rec["p0"], dev)
    shared = model.features(row, r) if features is None else features(model.features(row, r))
    with torch.enable_grad():
        energy, operator = model.b97(row, r, p, p0, shared, create_graph=False)
        gradient, = torch.autograd.grad(energy, r)
    grid = model.b97_grid(row, r.detach(), shared)
    points = int(grid.grid_weights.shape[-1])
    r0 = r.detach()
    shared0 = model.features(row, r0) if features is None else features(model.features(row, r0))
    kernels = []
    for s in teacher.symmetric:
        u = torch.zeros((), dtype=torch.float64, device=dev, requires_grad=True)
        with torch.enable_grad():
            e, _ = model.b97(row, r0, p.detach() + 2 * u * tensor(s, dev), p0, shared0, create_graph=True)
            first, = torch.autograd.grad(e, u, create_graph=True)
            second, = torch.autograd.grad(first, u)
        kernels.append(0.5 * float(second))
    return dict(points=points, energy=float(energy), operator=operator.detach().double().cpu().numpy(),
                force=-gradient.double().cpu().numpy(), kernels=np.asarray(kernels))


def k_model(model, rec, teacher, dev, features=None):
    from scripts.qm9_k_thc_linear import k_tda_quadratic
    t = rec["teacher"]
    row = rec["row"]
    r = tensor(np.asarray(t["positions_ang"]) / BOHR, dev).requires_grad_(True)
    p = tensor(teacher.dm, dev)
    p0 = tensor(rec["p0"], dev)
    overlap, ip = tensor(t["overlap"], dev), tensor(rec["ip"], dev)
    shared = model.features(row, r) if features is None else features(model.features(row, r))
    with torch.enable_grad():
        energy, operator = model.k(row, r, p, p0, overlap, ip, rec["owner"], shared)
        gradient, = torch.autograd.grad(energy, r)
    with torch.no_grad():
        context = model.k_context(row, r.detach(), overlap, ip, rec["owner"],
                                  (model.features(row, r.detach()) if features is None
                                   else features(model.features(row, r.detach()))))
        co = tensor(teacher.c[:, :teacher.nocc], dev).float()
        cv = tensor(teacher.c[:, teacher.nocc:], dev).float()
        quads = [float(k_tda_quadratic(context, co, cv, tensor(x, dev).float())) for x in teacher.x]
    return dict(points=int(model.k_shells * model.k_angular) * len(row["numbers"]), energy=float(energy),
                operator=operator.detach().double().cpu().numpy(), force=-gradient.double().cpu().numpy(),
                kernels=np.asarray(quads))


def j_on_prepared(cell, base, prepared_fn, rec, teacher, dev):
    """Cell J (ao charge mode) on a prepared point set: (energy, operator, force, kernels)."""
    from model.integrals.one_electron import overlap_of_positions
    from scripts.train_qm9_j_grid import cell_energy
    t = rec["teacher"]
    r = tensor(np.asarray(t["positions_ang"]) / BOHR, dev).requires_grad_(True)
    pmat = tensor(teacher.dm, dev).requires_grad_(True)
    owner = torch.as_tensor(rec["owner"], dtype=torch.long, device=dev)
    natm = len(rec["row"]["numbers"])
    with torch.enable_grad():
        prepared = prepared_fn(r)
        live_s = overlap_of_positions(r[None], tensor(t["overlap"], dev)[None], tensor(rec["ip"], dev)[None], owner,
                                      natm)[0]
        e = cell_energy(cell, base, prepared, pmat - tensor(rec["p0"], dev), live_s, "ao")
        op, gr = torch.autograd.grad(e, (pmat, r))
    with torch.no_grad():
        kernels = [4.0 * float(cell_energy(cell, base, prepared, tensor(s, dev), live_s.detach(), "ao"))
                   for s in teacher.symmetric]
    points = int(prepared.coordinates.shape[1])
    return dict(points=points, energy=float(e), operator=(0.5 * (op + op.mT)).double().cpu().numpy(),
                force=-gr.double().cpu().numpy(), kernels=np.asarray(kernels))


# ------------------------------------------------------------------------------------------------ errors
VECTORS = False      # --vectors: also write the per-atom force errors (component budgets, control B4)


def errors(entry, ref, rec, teacher, dev, natm):
    from scripts.qm9_cs_contract import teacher_errors
    t = rec["teacher"]
    d_op = entry["operator"] - ref["operator"]
    e = teacher_errors(tensor(d_op, dev), tensor(entry["force"] - ref["force"], dev), t, rec["ip"], rec["owner"])
    rms = {k: float(e[k].double().square().mean().sqrt()) for k in ("oo_mha", "ov_mha", "vv_mha", "force_mev_per_ang")}
    fock = teacher.fock_part(d_op)
    kernel = entry["kernels"] - ref["kernels"]
    out = dict(points_per_atom=entry["points"] / natm, energy_mha=1000 * (entry["energy"] - ref["energy"]), **rms,
               omega_mev=((fock + kernel) * HA_MEV).tolist(), omega_fock_mev=(fock * HA_MEV).tolist(),
               omega_kernel_mev=(kernel * HA_MEV).tolist())
    if VECTORS:
        out["force_error_mev_per_ang"] = e["force_mev_per_ang"].double().cpu().numpy().round(4).tolist()
        mo = teacher.c.T @ d_op @ teacher.c * 1000
        out["ov_block_mha"] = mo[:teacher.nocc, teacher.nocc:].round(5).tolist()
    return out


def cold_boundary(args_ckpt, dev, *, angular=None, heavy=None, hydrogen=None, plan=None, k_shells=None, k_angular=None):
    """The architecture at initialization: zero CDF heads (Treutler/M4 radial, Lebedev), any rule size."""
    from scripts.qm9_cs_boundary import ColdComponentBoundary
    from scripts.qm9_cs_grid_plans import grid_options_from_args
    from scripts.train_qm9_cs import MANIFEST
    a = args_ckpt
    options = grid_options_from_args(a)
    if heavy is not None:
        options.update(heavy_shells=heavy, hydrogen_shells=hydrogen)
    if plan is not None and plan != "model":
        options["b97_shell_plan"] = plan
    model = ColdComponentBoundary(MANIFEST, device=dev, b97_angular=int(angular or a["b97_angular"]), **options,
                                  seed=int(a["seed"]), k_shells=int(k_shells or a.get("k_shells", 6)),
                                  k_angular=int(k_angular or a.get("k_angular", 50)),
                                  k_gram_iterations=int(a.get("k_gram_iterations", 4)), b97_mode="full",
                                  cell_saturation=float(a.get("cell_saturation", 0.0)))
    for m in model.modules().values():
        m.requires_grad_(False)
    with torch.no_grad():   # T = I dualizer, as in the production model (train_qm9_cs --reset-core)
        model.core.radial_couplings.zero_()
        model.core.environment_network[-1].weight.zero_()
        model.core.environment_network[-1].bias.zero_()
    return model


def resampled_boundary(model, args_ckpt, dev, *, angular, heavy, hydrogen, plan, k_shells=None, k_angular=None):
    """The trained model on a grid of another size: the architecture built at (angular, heavy, hydrogen) for B97 / J and
    (k_shells, k_angular) for the exchange chart, with every trained parameter copied in (the shapes are
    template-independent; the buffers are the new template's own).  The trunk is shared with ``model``."""
    cold = cold_boundary(args_ckpt, dev, angular=angular, heavy=heavy, hydrogen=hydrogen, plan=plan,
                         k_shells=k_shells, k_angular=k_angular)
    trained = model.modules()
    with torch.no_grad():
        for name, module in cold.modules().items():
            source = dict(trained[name].named_parameters())
            for n, p in module.named_parameters():
                if n.startswith("backbone."):
                    continue
                if source[n].shape != p.shape:
                    raise ValueError(f"{name}.{n}: parameter shape depends on the grid size")
                p.copy_(source[n])
    cold.master.backbone = model.master.backbone         # one trunk (its parameters are the trained ones)
    cold.k_weights = model.k_weights
    return cold


def resampled_j_master(boundary, j_state, shell_plan):
    """The trained J grid heads on ``boundary``'s B97 template (shell_plan: None = the boundary's B97 point set)."""
    master = boundary.new_j_grid_master("b97", shell_plan)
    with torch.no_grad():
        for n, p in master.named_parameters():
            if n.startswith("backbone."):
                continue
            if j_state[n].shape != p.shape:
                raise ValueError(f"J grid {n}: parameter shape depends on the grid size")
            p.copy_(j_state[n].to(p))
    return master


def clear_caches(boundary):
    """Drop the per-composition templates and controller clones of a boundary (test molecules rarely share one)."""
    boundary.clones.clear()
    boundary._j_clones.clear()
    for source in (boundary.b97_source, boundary.k_chart, boundary.k_source):
        source.cache.clear()


def standard_points(t, atom_grid=None, level=None):
    """PySCF's standard molecular grid (a level, or explicit atom grids without pruning) at a record's geometry."""
    from pyscf.dft import gen_grid
    from model.integrals.one_electron import build_mol
    mol = build_mol(tuple(int(z) for z in t["numbers"]), np.asarray(t["positions_ang"]) / 0.529177210903, "def2-svpd")
    grids = gen_grid.Grids(mol)
    if atom_grid is not None:
        grids.atom_grid = {mol.atom_symbol(i): (atom_grid["H"] if mol.atom_symbol(i) == "H" else atom_grid["heavy"])
                           for i in range(mol.natm)}
        grids.prune = None
    else:
        grids.level = level
    grids.build()
    return mol, grids.coords, grids.weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--j-grid", type=Path, required=True)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--test", type=int, default=0, help="the first N QM9 test molecules (sorted ids)")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--components", nargs="+", default=["b97", "k", "j"])
    p.add_argument("--families", nargs="+", default=["trained", "cold", "element_mean", "standard"])
    p.add_argument("--mean-molecules", type=int, default=64, help="training geometries for the element means")
    p.add_argument("--nstates", type=int, default=3)
    p.add_argument("--thc-pair-cutoff", type=float, default=12.0)
    p.add_argument("--cache", type=Path, default=None, help="directory of teacher TDA amplitudes")
    p.add_argument("--vectors", action="store_true", help="per-atom force errors and the OV block in the rows")
    p.add_argument("--k-execution", choices=("dense", "linear"), default="dense",
                   help="THC K evaluation of the trained / element-mean / cold models (linear: streamed, T = I)")
    p.add_argument("--cold-k", nargs="+", default=None, metavar="SHELLSxLEBEDEV",
                   help="cold K chart sizes (default: " + " ".join(f"{s}x{n}" for s, n in COLD_K) + ")")
    p.add_argument("--k-becke-cutoff", type=float, default=None, metavar="ANG",
                   help="Becke candidate radius of the K chart points (default: the model's 6 A).  Cold charts of 16 "
                        "or more radial shells put points beyond 6 A from their owner, where "
                        "model.grids.becke.becke_partition_weights_radius can drop the owner from the "
                        "candidate set (the point then gets the nearest atom's weight); a radius beyond every "
                        "point-atom distance (e.g. 25 A for QM9) gives the all-atom Becke partition")
    p.add_argument("--resample", nargs="+", default=None, metavar="LEBEDEVxHEAVYxH",
                   help="B97 / J sizes of the resampled family (default: 6 Lebedev orders x 6 radial ranks)")
    p.add_argument("--resample-k", nargs="+", default=None, metavar="SHELLSxLEBEDEV",
                   help="exchange chart sizes of the resampled family (default: " +
                        " ".join(f"{s}x{n}" for s, n in RESAMPLE_K) + ")")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    global VECTORS
    VECTORS = bool(a.vectors)
    cold_k = COLD_K if a.cold_k is None else [tuple(int(v) for v in s.lower().split("x")) for s in a.cold_k]
    resample = RESAMPLE if a.resample is None else [tuple(int(v) for v in s.lower().split("x")) for s in a.resample]
    resample_k = RESAMPLE_K if a.resample_k is None else [tuple(int(v) for v in s.lower().split("x"))
                                                          for s in a.resample_k]

    def k_execution(m):
        """K evaluation options of a model (the K chart only: becke_cutoff_ang is read by k_points alone)."""
        if a.k_execution == "linear":
            from scripts.qm9_k_thc_linear import LinearKOptions
            # every AO on every atom's dual-chart support (no 12 A radius, no shell-reach screening): the dense
            # path's uncut chart, also for large cold charts whose points reach 6-7 A from their owner
            m.set_k_execution("linear", LinearKOptions(support_radius_ang=30.0, shell_reach_log=0.0))
        if a.k_becke_cutoff is not None:
            m.config["becke_cutoff_ang"] = float(a.k_becke_cutoff)
        return m
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.qm9_gaussian_cell_j import GaussianCellJ
    from scripts.train_qm9_cs import Records
    from scripts.train_qm9_j_grid import j_grid
    dev = torch.device("cuda")
    ckpt_args = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["args"]
    model = load_model(a.checkpoint)
    model.config["thc_pair_cutoff_angstrom"] = float(a.thc_pair_cutoff)
    if "k" in a.components:
        k_execution(model)
    records = Records(use_extension=False)
    ids = a.ids or sorted(records.roster["test"])[a.offset:a.offset + a.test]
    # J: the cell J on the learned J grid (the runtime J), its untrained (B97-head) and cold initial grids
    cell = GaussianCellJ(0.0, 1.0, points="b97", chunk=2048, linear_min_points=10 ** 9)
    base = float(model.config["width_scale"]) * cell.width_scale
    jck = torch.load(a.j_grid, map_location=dev, weights_only=False)
    # the J grid's layout: a J-grid run's args, or the j_grid entry of a joint run (as ColdComponentBoundary.attach_j_grid)
    j_args = jck.get("j_grid") or jck.get("args", {})
    j_learned = model.new_j_grid_master(j_args.get("template", "b97"), j_args.get("shell_plan"))
    j_learned.load_state_dict(jck["j_master"], strict=False)
    j_b97heads = model.new_j_grid_master(j_args.get("template", "b97"), j_args.get("shell_plan"))
    # element means of the trunk features over training geometries
    means = None
    if "element_mean" in a.families:
        rows = [records.load(c)["row"] for c in records.available("train")[:a.mean_molecules]]
        means = element_mean_features(model, rows, dev)
    colds = {}
    if "cold" in a.families:
        for spec in COLD_B97:
            if "b97" in a.components or "j" in a.components:
                colds[("b97",) + spec] = None
        if "k" in a.components:
            for spec in cold_k:
                colds[("k",) + spec] = None
    resampled = {}      # ("b97", angular, heavy, hydrogen) / ("k", shells, angular) -> boundary (built on first use)
    j_plan = j_args.get("shell_plan")

    def resampled_b97(spec):
        key = ("b97",) + spec
        if key not in resampled:
            at_trained = spec == TRAINED_B97
            boundary = resampled_boundary(model, ckpt_args, dev, angular=spec[0], heavy=spec[1], hydrogen=spec[2],
                                          plan=ckpt_args.get("b97_shell_plan", "none") if at_trained else "none")
            boundary.j_resampled = resampled_j_master(boundary, jck["j_master"], j_plan if at_trained else None)
            resampled[key] = boundary
        return resampled[key]

    def resampled_k(spec):
        key = ("k",) + spec
        if key not in resampled:
            boundary = k_execution(resampled_boundary(model, ckpt_args, dev, angular=TRAINED_B97[0],
                                                      heavy=TRAINED_B97[1], hydrogen=TRAINED_B97[2],
                                                      plan=ckpt_args.get("b97_shell_plan", "none"),
                                                      k_shells=spec[0], k_angular=spec[1]))
            boundary.config["thc_pair_cutoff_angstrom"] = float(a.thc_pair_cutoff)
            resampled[key] = boundary
        return resampled[key]

    def resample_label(spec):
        return f"{spec[0]}x{spec[1]}/{spec[2]}" + ("+plan" if spec == TRAINED_B97 else "")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.output.exists():       # resume (requeued jobs): molecules already written are skipped
        done = {json.loads(line)["id"] for line in a.output.read_text().splitlines() if line.strip()}
    for cid in ids:
        if cid in done:
            continue
        tick = time.perf_counter()
        rec = records.load(cid)
        t = rec["teacher"]
        natm = len(t["numbers"])
        teacher = Teacher(t, a.nstates, (a.cache / f"{cid}.npz") if a.cache else None)
        base_row = dict(id=cid, atoms=natm, omegas_ev=(teacher.omegas * 27.211386245988).tolist())
        if a.k_execution != "dense" and "k" in a.components:
            base_row["k_execution"] = a.k_execution
        if a.k_becke_cutoff is not None and "k" in a.components:
            base_row["k_becke_cutoff_ang"] = float(a.k_becke_cutoff)
        feats = (lambda s: override_features(s, means, t["numbers"])) if means is not None else None
        out = []

        def emit(component, family, label, entry, ref):
            cost = {}
            if callable(entry):          # deferred evaluation: a variant that runs out of GPU memory is skipped
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                try:
                    entry = entry()
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    out.append(dict(base_row, component=component, family=family, grid=label, error="oom",
                                    peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)))
                    return
                torch.cuda.synchronize()
                cost = dict(model_seconds=round(time.perf_counter() - start, 2),
                            peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
            row = dict(base_row, component=component, family=family, grid=label, **errors(entry, ref, rec, teacher,
                                                                                              dev, natm), **cost)
            out.append(row)

        if "b97" in a.components:
            ref = teacher.b97_evaluate(teacher.mf)
            check = dict(energy=float(ref["energy"] - t["energy_semilocal_xc_ha"]),
                         operator=float(np.abs(ref["operator"] - t["v_semilocal_alpha_ao"]).max()),
                         force=float(np.abs(ref["force"] - t["force_semilocal_fixed_p_ha_per_bohr"]).max()))
            base_row["b97_reference_check"] = check
            if "trained" in a.families:
                emit("b97", "trained", "trained", b97_model(model, rec, teacher, dev), ref)
            if means is not None:
                emit("b97", "element_mean", "element_mean", b97_model(model, rec, teacher, dev, features=feats), ref)
            if "cold" in a.families:
                for spec in COLD_B97:
                    key = ("b97",) + spec
                    if colds[key] is None:
                        colds[key] = cold_boundary(ckpt_args, dev, angular=spec[0], heavy=spec[1], hydrogen=spec[2],
                                                   plan=spec[3])
                    emit("b97", "cold", f"{spec[1]}/{spec[2]}x{spec[0]}" + ("" if spec[3] == "none" else "+plan"),
                         b97_model(colds[key], rec, teacher, dev), ref)
            if "resampled" in a.families:
                for spec in resample:
                    emit("b97", "resampled", resample_label(spec),
                         lambda m=resampled_b97(spec): b97_model(m, rec, teacher, dev), ref)
            if "standard" in a.families:
                for spec in PYSCF_STANDARD:
                    emit("b97", "treutler_lebedev", f"{spec[0]}/{spec[1]}x{spec[2]}",
                         teacher.b97_evaluate(teacher.b97_grid(atom_grid=spec)), ref)
                for level in NWCHEM_LEVELS:
                    emit("b97", "nwchem_pruned", f"level{level}", teacher.b97_evaluate(teacher.b97_grid(level=level)), ref)
                emit("b97", "sg1", "SG-1", teacher.b97_evaluate(teacher.b97_grid(sg1=True)), ref)
        if "k" in a.components:
            dp = teacher.dm - rec["p0"]
            kdp = teacher.k_weighted(dp, hermi=1)
            # exact one-sided TDA exchange form <T, K_w[T]> (sign and factor fixed against the THC below)
            quads = np.array([float((tr * teacher.k_weighted(tr, hermi=0)).sum()) for tr in teacher.transitions])
            ref = dict(energy=-0.25 * float((dp * kdp).sum()), operator=np.asarray(rec["target"]["k"][0]),
                       force=np.asarray(rec["target"]["k"][1]), kernels=-quads)
            base_row["k_reference_check"] = dict(
                energy_vs_bank=float(ref["energy"] - (t["energy_exact_exchange_weighted_ha"]
                                                       - np.load(records.path(cid, "k0"))["energy_k0_affine_ha"])),
                operator_vs_minus_half_k=float(np.abs(ref["operator"] + 0.5 * kdp).max()))
            # GPU4PySCF sizes its exchange / TDA work to the free device memory and keeps it in the CuPy pool: release
            # it before the PyTorch THC evaluations (else they can run out of memory at ~2 GiB of their own)
            teacher.cp.get_default_memory_pool().free_all_blocks()
            if "trained" in a.families:
                emit("k", "trained", "trained", lambda: k_model(model, rec, teacher, dev), ref)
            if means is not None:
                emit("k", "element_mean", "element_mean", k_model(model, rec, teacher, dev, features=feats), ref)
            if "cold" in a.families:
                for spec in cold_k:
                    key = ("k",) + spec
                    if colds[key] is None:
                        colds[key] = k_execution(cold_boundary(ckpt_args, dev, k_shells=spec[0], k_angular=spec[1]))
                        colds[key].config["thc_pair_cutoff_angstrom"] = float(a.thc_pair_cutoff)
                    emit("k", "cold", f"{spec[0]}x{spec[1]}", lambda m=colds[key]: k_model(m, rec, teacher, dev), ref)
            if "resampled" in a.families:
                for spec in resample_k:
                    emit("k", "resampled", f"{spec[0]}x{spec[1]}",
                         lambda m=resampled_k(spec): k_model(m, rec, teacher, dev), ref)
        if "j" in a.components:
            dp = teacher.dm - rec["p0"]
            jdp = teacher.j_matrix(dp)
            ref = dict(energy=0.5 * float((dp * jdp).sum()), operator=np.asarray(rec["target"]["j"][0]),
                       force=np.asarray(rec["target"]["j"][1]),
                       kernels=np.array([2.0 * float((s * teacher.j_matrix(s)).sum()) for s in teacher.symmetric]))
            base_row["j_reference_check"] = dict(
                energy_vs_bank=float(ref["energy"] - np.load(records.path(cid, "j0"))["energy_delta_j_ha"]),
                operator_vs_j=float(np.abs(ref["operator"] - jdp).max()))
            row = rec["row"]

            def learned_grid(master, features=None):
                def prepare(r):
                    shared = model.features(row, r)
                    if features is not None:
                        shared = features(shared)
                    return j_grid(model, master, row, r, shared)
                return prepare
            if "trained" in a.families:
                emit("j", "trained", "trained", j_on_prepared(cell, base, learned_grid(j_learned), rec, teacher, dev), ref)
                emit("j", "trained_b97_heads", "B97 grid heads",
                     j_on_prepared(cell, base, learned_grid(j_b97heads), rec, teacher, dev), ref)
            if means is not None:
                emit("j", "element_mean", "element_mean",
                     j_on_prepared(cell, base, learned_grid(j_learned, feats), rec, teacher, dev), ref)
            if "cold" in a.families:
                for spec in COLD_B97:
                    key = ("b97",) + spec
                    if colds.get(key) is None:
                        colds[key] = cold_boundary(ckpt_args, dev, angular=spec[0], heavy=spec[1], hydrogen=spec[2],
                                                   plan=spec[3])
                    cold = colds[key]

                    def prepare(r, cold=cold):
                        return cold.b97_grid(row, r, cold.features(row, r))
                    emit("j", "cold", f"{spec[1]}/{spec[2]}x{spec[0]}" + ("" if spec[3] == "none" else "+plan"),
                         j_on_prepared(cell, base, prepare, rec, teacher, dev), ref)
                # the J architecture itself untrained: zero CDF heads on the trained J grid's own shell plan
                if colds.get("jplan") is None:
                    colds["jplan"] = cold_boundary(ckpt_args, dev, angular=146, heavy=int(ckpt_args["heavy_shells"]),
                                                   hydrogen=int(ckpt_args["hydrogen_shells"]),
                                                   plan=j_args["shell_plan"])
                cold = colds["jplan"]

                def prepare(r, cold=cold):
                    return cold.b97_grid(row, r, cold.features(row, r))
                emit("j", "cold", "J plan", j_on_prepared(cell, base, prepare, rec, teacher, dev), ref)
            if "resampled" in a.families:
                for spec in resample:
                    boundary = resampled_b97(spec)

                    def prepare(r, m=boundary):
                        return j_grid(m, m.j_resampled, row, r, m.features(row, r))
                    emit("j", "resampled", resample_label(spec),
                         lambda prepare=prepare: j_on_prepared(cell, base, prepare, rec, teacher, dev), ref)
            if "standard" in a.families:
                from types import SimpleNamespace
                from model.grids.ao import eval_ao_values
                template, _, _ = model.topology(row)
                specs = [("treutler_lebedev", f"{s[0]}/{s[1]}x{s[2]}", dict(heavy=(s[0], s[2]), H=(s[1], s[2]))
                          ) for s in PYSCF_STANDARD[:5]] + [("nwchem_pruned", f"level{lv}", lv) for lv in (0, 1, 2, 3)]
                for family, label, spec in specs:
                    _, coords, weights = (standard_points(t, level=spec) if isinstance(spec, int)
                                          else standard_points(t, atom_grid=spec))
                    x, w = tensor(coords, dev), tensor(weights, dev)

                    def prepare(r, x=x, w=w):
                        ao = eval_ao_values(template.basis, r, x).double()
                        return SimpleNamespace(coordinates=x[None], grid_weights=w[None], ao=ao[None])
                    emit("j", family + "_fixed_points", label, j_on_prepared(cell, base, prepare, rec, teacher, dev),
                         ref)
        with a.output.open("a") as fh:
            for row in out:
                fh.write(json.dumps(row) + "\n")
        brief = {f"{r['component']}:{r['family']}:{r['grid']}": (round(r["points_per_atom"]), round(r["force_mev_per_ang"], 1),
                                                                 round(r["energy_mha"], 3),
                                                                 [round(v, 1) for v in r["omega_mev"][:2]])
                 for r in out if "error" not in r}
        print(json.dumps(dict(id=cid, atoms=natm, seconds=round(time.perf_counter() - tick, 1),
                              checks={k: v for k, v in base_row.items() if k.endswith("_check")}, rows=brief)),
              flush=True)
        for boundary in resampled.values():
            clear_caches(boundary)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
