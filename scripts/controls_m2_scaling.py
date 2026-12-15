#!/usr/bin/env python3
"""Cost breakdown and size scaling of the M2 runtime (control F1).

Supercells of one W64 record (nx x ny x nz copies; the 161^3 mesh is scaled to keep its spacing): a cold S0 SCF
(from the reference-atom Fock), then the MD-like costs at the converged state: one Fock build per SCF cycle and
its parts, a 3-cycle warm SCF, the S0 force pass, a ROKS S1 solve from HOMO -> LUMO, one ROKS evaluation and the S1
force pass; per-term timers (GPU synchronized) and peak GPU memory.  W16 / W32 cells are not valid for this
functional (R_c = 6 A > L/2), so the ladder starts at W64.

Usage: controls_m2_scaling.py RECORD --cells 1,1,1 2,1,1 2,2,1 2,2,2 --output scaling.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903


def supercell(rec, n):
    nx, ny, nz = n
    cell = np.asarray(rec["cell_angstrom"])
    shifts = [i * cell[0] + j * cell[1] + k * cell[2] for i in range(nx) for j in range(ny) for k in range(nz)]
    pos = np.concatenate([np.asarray(rec["positions_angstrom"]) + s for s in shifts])
    numbers = np.tile(np.asarray(rec["atomic_numbers"]), len(shifts))
    big = np.diag([nx, ny, nz]) @ cell
    return dict(atomic_numbers=numbers, positions_angstrom=pos, cell_angstrom=big, cell_bohr=big / BOHR_ANG,
                basis_id=np.asarray("gth-dzvp"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("record", type=Path)
    p.add_argument("--cells", nargs="+", default=["1,1,1", "2,1,1", "2,2,1"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-s1", action="store_true")
    p.add_argument("--save-forces", type=Path, default=None,
                   help="directory: S0 / S1 forces and energies per cell as <cells>.npz (M2 re-checks of shared code)")
    p.add_argument("--mesh-cache-gb", type=lambda v: v if v == "auto" else float(v), default="auto",
                   help="AO-value cache of the uniform mesh ('auto', the runtime default: the whole mesh when it fits "
                        "25%% of the GPU memory, else 8 GB, which holds W64 fully and W256 in part)")
    p.add_argument("--exchange-backend", choices=("ao", "mo"), default="ao",
                   help="point exchange in the AO basis (linear scaling) or the historical MO form")
    p.add_argument("--checkpoint", default="${M2_XC}")
    p.add_argument("--exchange-checkpoint", default="${M2_X}")
    p.add_argument("--k0-tables", default="${K0_TABLES}")
    p.add_argument("--rvv10-kernel", default="${RVV10_KERNEL}")
    p.add_argument("--architecture-config", type=Path, required=True)
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    a = p.parse_args()
    for key in ("checkpoint", "exchange_checkpoint", "k0_tables", "rvv10_kernel"):
        setattr(a, key, os.path.expandvars(getattr(a, key)))
    import gpu4pyscf  # noqa: F401
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    from scripts.w64_records import load_record
    base = dict(load_record(str(a.record)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    log = a.output.open("a")
    for spec in a.cells:
        n = tuple(int(v) for v in spec.split(","))
        rec = supercell(base, n)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        mesh = [161 * k + (161 * k + 1) % 2 for k in n]     # same spacing, odd (rVV10 needs odd meshes): 322 -> 323
        model = FastPBEh40ROKS(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
                               exchange_checkpoint=a.exchange_checkpoint, exchange_rule=(8, 4, 50), mesh=mesh,
                               architecture_config=a.architecture_config, pseudo=a.pseudo,
                               work_dir=Path(f"/tmp/rev_m2_scale_{'x'.join(map(str, n))}"),
                               keep_grid_graph=int(np.prod(n)) <= 2, mesh_cache_gb=a.mesh_cache_gb,
                               exchange_backend=a.exchange_backend)
        setup = time.perf_counter() - tick
        r = torch.as_tensor(rec["positions_angstrom"] / BOHR_ANG, dtype=torch.float64, device=model.dev)
        row = dict(cells=list(n), atoms=len(rec["atomic_numbers"]), nao=model.nao, mesh=mesh, setup_s=round(setup, 1),
                   gpu=torch.cuda.get_device_name(0), mesh_cache_gb=a.mesh_cache_gb, exchange_backend=a.exchange_backend)
        t = model.timer
        t.seconds.clear()
        tick = time.perf_counter()
        model.prepare(r)
        row["prepare_s"] = round(time.perf_counter() - tick, 2)
        stage = {}

        def mark(name):
            stage[name] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            torch.cuda.reset_peak_memory_stats()
        mark("prepare")
        row["prepare_parts"] = {k: round(v, 3) for k, v in t.seconds.items()}
        mc = model.g["m_cache"]
        row["mesh_cache_fraction"] = round(mc.cached_batches / max(len(mc.entries), 1), 3)
        tick = time.perf_counter()
        s0 = model.scf(model.cold_orbitals(), tol_grad=1e-5, tol_energy=1e-6, max_cycle=80)
        row.update(cold_scf_s=round(time.perf_counter() - tick, 2), cold_scf_cycles=s0["cycles"],
                   cold_scf_converged=bool(s0["converged"]), energy_per_water=s0["energy"] / (row["atoms"] / 3))
        mark("cold_scf")
        # one Fock build and its parts at the converged density
        t.seconds.clear()
        tick = time.perf_counter()
        model.fock(s0["c_occ"])
        row["fock_build_s"] = round(time.perf_counter() - tick, 3)
        row["fock_parts"] = {k: round(v, 3) for k, v in t.seconds.items()}
        t.seconds.clear()
        tick = time.perf_counter()
        warm = model.scf(s0["c_occ"], tol_grad=0.0, tol_energy=0.0, max_cycle=3)
        row["warm_scf_3cycles_s"] = round(time.perf_counter() - tick, 2)
        t.seconds.clear()
        tick = time.perf_counter()
        f0, _ = model.forces(warm["c_occ"], warm["mo_energy"][:model.nocc])
        row["s0_forces_s"] = round(time.perf_counter() - tick, 2)
        mark("s0_forces")
        row["force_parts"] = {k: round(v, 3) for k, v in t.seconds.items()}
        if not a.no_s1:
            model.prepare(r)
            t.seconds.clear()
            tick = time.perf_counter()
            s1 = model.roks(warm["mo_coeff"], tol=1e-4, max_iter=150)
            row.update(s1_solve_s=round(time.perf_counter() - tick, 2), s1_evaluations=s1["iterations"],
                       s1_converged=bool(s1["converged"]))
            mark("s1_solve")
            t.seconds.clear()
            tick = time.perf_counter()
            model.roks_fock(s1["c"])
            row["s1_evaluation_s"] = round(time.perf_counter() - tick, 3)
            row["s1_evaluation_parts"] = {k: round(v, 3) for k, v in t.seconds.items()}
            t.seconds.clear()
            tick = time.perf_counter()
            f1 = model.roks_forces()
            row["s1_forces_s"] = round(time.perf_counter() - tick, 2)
            row["s1_energy"] = float(s1["energy"]) if "energy" in s1 else None
            mark("s1_forces")
        mark("end")
        if a.save_forces is not None:
            import numpy
            a.save_forces.mkdir(parents=True, exist_ok=True)
            def host(f):
                f = f[0] if isinstance(f, (tuple, list)) else f          # (forces, parts) of roks_forces
                return f.detach().double().cpu().numpy() if torch.is_tensor(f) else numpy.asarray(f, dtype=float)
            numpy.savez(a.save_forces / ("cells_" + "x".join(str(c) for c in n) + ".npz"), s0_force=host(f0),
                     s1_force=host(f1) if not a.no_s1 else numpy.zeros(0), s0_energy=float(s0["energy"]))
        row["peak_memory_gb_by_stage"] = stage
        row["peak_memory_gb"] = max(stage.values())
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
