#!/usr/bin/env python3
"""Control C1 (M1): rotation, translation and permutation (non-)invariance, self-consistently.

For each molecule: the identity frame, --rotations random rigid rotations about the centre of mass (one fixed seeded
set for every molecule), --translations random translations and --permutations random atom orderings.  Each frame
is a full evaluation of the engine:
  model    the organic linear runtime (configure 'linear': tiled B97, linear THC K at 12 A, cell J on the learned J
           grid when MLES_J_GRID is set, MLES_ML_J=0), SCF + 3 TDA roots + the analytic S0 force;
  teacher  GPU4PySCF wB97X-D/def2-SVPD at grid level --level (+ CHG dispersion), SCF + TDA + S0 gradient.
Recorded per frame, mapped back to the reference frame (forces and dipole rotated back, atoms un-permuted): total
energy, S0 forces, S1-S3 roots, dipole, net force sum_A F_A and net torque sum_A (R_A - R_com) x F_A (an invariant
model gives zero for both).

Usage: controls_c1_invariance.py {model CKPT | teacher} --molecules M.json --output rows.jsonl
       [--rotations 24 --translations 4 --permutations 4 --level 4 --b97-angular N --start 0 --count 1000]
M.json: [{"id", "numbers", "positions_ang"}, ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BOHR = 0.52917721092


def random_rotations(n, seed=20261012):
    """Uniform random rotations (QR of Gaussian matrices, det +1)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))[None, :]
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        out.append(q)
    return out


def frames(numbers, x, a):
    """(label, numbers', x', back) with back(force', dipole') -> reference-frame quantities."""
    masses = np.array([{1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998}[int(z)] for z in numbers])
    com = (masses[:, None] * x).sum(0) / masses.sum()
    out = [("identity", list(numbers), x.copy(), lambda f, d: (f, d))]
    for k, q in enumerate(random_rotations(a.rotations)):
        xr = (x - com) @ q.T + com
        out.append((f"rotation{k}", list(numbers), xr, lambda f, d, q=q: (f @ q, d @ q)))
    rng = np.random.default_rng(7)
    for k in range(a.translations):
        shift = rng.uniform(-5, 5, size=3)
        out.append((f"translation{k}", list(numbers), x + shift, lambda f, d: (f, d)))
    for k in range(a.permutations):
        perm = rng.permutation(len(numbers))
        inverse = np.argsort(perm)
        out.append((f"permutation{k}", [numbers[i] for i in perm], x[perm],
                    lambda f, d, inverse=inverse: (f[inverse], d)))
    return out


class ModelRunner:
    def __init__(self, checkpoint, roots, b97_angular=None):
        from gpu4pyscf import dft as _gpu  # noqa: F401
        import torch
        from scripts.check_qm9_cs_dense_scf import load_model
        from scripts.check_qm9_cs_linear_runtime import configure
        self.torch = torch
        if b97_angular:
            import os
            from scripts.qm9_cs_boundary import ColdComponentBoundary
            from scripts.qm9_cs_grid_plans import grid_options_from_args
            from scripts.qm9_gaussian_cell_j import attach_from_args
            from scripts.train_qm9_cs import FREE_ATOMS, MANIFEST, parse_overrides
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            args = state["args"]
            os.environ["MLES_BECKE_ITERATIONS"] = str(args.get("becke_iterations", 3))
            options = grid_options_from_args(args)
            options.pop("b97_shell_plan", None)     # the shell plan is defined on the 146-point rule
            model = ColdComponentBoundary(MANIFEST, device=torch.device("cuda"), b97_angular=int(b97_angular),
                                          **options, seed=int(args["seed"]),
                                          k_shells=int(args.get("k_shells", 6)), k_angular=int(args.get("k_angular", 50)),
                                          k_gram_iterations=int(args.get("k_gram_iterations", 4)),
                                          b97_mode=("full" if args.get("b97_full_integrand") else args.get("b97_mode")),
                                          cell_saturation=float(args.get("cell_saturation", 0.0)))
            if "j" in state["model"]:        # an ML-J readout (absent from runs that train the J grid instead)
                model.attach_j(FREE_ATOMS, overrides=parse_overrides(args.get("j_override") or []),
                               own_trunk=bool(args.get("j_own_trunk")))
            attach_from_args(model, args)
            from scripts.qm9_cs_grid_plans import load_module_state
            for name, module in model.modules().items():     # template-shaped buffers of the new order are kept
                load_module_state(module, state["model"][name])
            if getattr(model, "j", None) is not None and "j_scales" in state["model"]:
                model.j.scales = tuple(t.to(model.device) for t in state["model"]["j_scales"])
            for m in model.modules().values():
                m.requires_grad_(False)
            model.trunk.eval()
            self.model = model
        else:
            self.model = load_model(checkpoint)
        self.options = configure(self.model, "linear")
        self.roots = roots

    def __call__(self, numbers, x):
        torch = self.torch
        from scripts.qm9_cs_excited_force import ground_and_excited_forces
        from scripts.qm9_cs_runtime import GeometryContext
        from scripts.qm9_cs_tda import QM9TDA
        ctx = GeometryContext(self.model, numbers, x, k0_mode="pair_ri", one_electron=self.options["one_electron"])
        scf = ctx.scf(tolerance=5e-7, solver=self.options["solver"], lindep_threshold=self.options.get("lindep"))
        tda = QM9TDA(ctx, scf)
        sol = tda.solve(roots=self.roots, tolerance=1e-5, maximum_subspace=200)
        out, _ = ground_and_excited_forces(ctx, scf, tda, torch.zeros(0, 1, 1, device=ctx.device))
        mol = ctx.mol
        density = scf.density.double().cpu().numpy()
        r_ints = mol.intor("int1e_r")
        dipole = -np.einsum("xij,ji->x", r_ints, density) + (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0)
        energy = float(out[0]["ground_energy_ha"])
        roots = np.array([float(w) for w in sol.eigenvalues])
        return energy, np.asarray(out[0]["force"]), roots, dipole


class TeacherRunner:
    def __init__(self, roots, level):
        self.roots, self.level = roots, level

    def __call__(self, numbers, x):
        import cupy as cp
        from gpu4pyscf import dft
        from model.hybrid.chg_dispersion import chg_dispersion
        from model.integrals.one_electron import build_mol
        mol = build_mol(tuple(int(z) for z in numbers), np.asarray(x) / BOHR, "def2-svpd")
        mf = dft.RKS(mol, xc="wb97xd")
        mf.grids.level = self.level
        mf.conv_tol = 1e-10
        mf.verbose = 0
        mf.kernel()
        g = np.asarray(cp.asnumpy(mf.nuc_grad_method().kernel()))
        td = mf.TDA()
        td.nstates = self.roots
        td.verbose = 0
        td.kernel()
        disp = chg_dispersion(mol.atom_charges(), mol.atom_coords())
        energy = float(mf.e_tot) + float(disp.energy_ha)
        force = -(g + np.asarray(disp.gradient_ha_per_bohr))
        dm = np.asarray(cp.asnumpy(mf.make_rdm1()))
        dipole = (-np.einsum("xij,ji->x", mol.intor("int1e_r"), dm)
                  + (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0))
        roots = np.asarray(cp.asnumpy(cp.asarray(td.e)))
        cp.get_default_memory_pool().free_all_blocks()
        return energy, force, roots, dipole


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["model", "teacher"])
    p.add_argument("checkpoint", nargs="?", default=None)
    p.add_argument("--molecules", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--task", type=int, default=0, help="array task: molecules start + task*count ...")
    p.add_argument("--rotations", type=int, default=24)
    p.add_argument("--translations", type=int, default=4)
    p.add_argument("--permutations", type=int, default=4)
    p.add_argument("--roots", type=int, default=3)
    p.add_argument("--level", type=int, default=4)
    p.add_argument("--b97-angular", type=int, default=None, help="model: trained heads on another Lebedev order")
    p.add_argument("--warmup", choices=["each", "first", "none"], default="each",
                   help="untimed warm-up evaluation per molecule (each), once (first: scans of one system), never")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    molecules = json.loads(a.molecules.read_text())
    first = a.start + a.task * a.count
    picks = molecules[first:first + a.count]
    runner = (ModelRunner(a.checkpoint, a.roots, a.b97_angular) if a.engine == "model"
              else TeacherRunner(a.roots, a.level))
    done = set()
    if a.output.exists():
        done = {(r["id"], r["frame"]) for r in map(json.loads, a.output.read_text().splitlines()) if r.get("frame")}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for index, m in enumerate(picks):
        numbers, x = list(m["numbers"]), np.asarray(m["positions_ang"], dtype=float)
        if a.warmup == "each" or (a.warmup == "first" and index == 0):
            runner(numbers, x)                     # untimed warm-up (compile, caches)
        for label, z, xf, back in frames(numbers, x, a):
            if (m["id"], label) in done:
                continue
            tick = time.perf_counter()
            energy, force, roots, dipole = runner(z, xf)
            seconds = time.perf_counter() - tick
            r_bohr = xf / BOHR
            masses = np.array([{1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998}[int(v)] for v in z])
            com = (masses[:, None] * r_bohr).sum(0) / masses.sum()
            net = force.sum(0)
            torque = np.cross(r_bohr - com, force).sum(0)
            f_ref, d_ref = back(force, dipole)
            row = dict(id=m["id"], frame=label, engine=a.engine, level=a.level if a.engine == "teacher" else None,
                       b97_angular=a.b97_angular, atoms=len(z), energy_ha=energy, roots_ha=roots.tolist(),
                       force_ha_bohr=np.asarray(f_ref).tolist(), dipole_au=np.asarray(d_ref).tolist(),
                       net_force_ha_bohr=net.tolist(), net_torque_ha=torque.tolist(), seconds=seconds)
            with a.output.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(dict(id=m["id"], frame=label, energy=energy, seconds=round(seconds, 2))), flush=True)


if __name__ == "__main__":
    main()
