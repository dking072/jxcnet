#!/usr/bin/env python3
"""Fig. 3 hydrated-electron spin densities: the periodic model's ROKS S1 hole and electron orbitals at frames of two
test-6 trajectories (44: HAT, 0: PCET; start, 10 fs and the crossing mark), on the model's uniform mesh.

For every frame the geometry is read from the run's trajectory.xyz, and the S1 state is solved as at a vertical
excitation of the MD driver (scripts/pbeh40_fast_md.py): reference-atom start, S0 SCF, ROKS S1 from its HOMO/LUMO.
The electron analysis of the driver (centre and radius of gyration of the open-shell density without the radical O's
1.5 A sphere) is repeated and stored next to the value the trajectory logged, which checks that the frame's S1 is the
state the dynamics followed.  Writes one npz per frame: the hole and electron orbital densities |a|^2, |b|^2
(bohr^-3, float16, mesh order i, j, k), the mesh, cell and positions.  GPU (the periodic runtime).

Usage (repository root, the periodic model's inputs as in the test-6 runs):
    python -m scripts.he_spin_snapshots --runs <trajectories> --output <dir> --checkpoint <m2c2oo_xc.pt> \
        --exchange-checkpoint <best_x.pt> --k0-tables <pair_ri_k0_gth_dzvp_b17.pt> \
        --rvv10-kernel <rVV10_kernel_table.dat> --architecture-config <w64-qualify-o16-h8-a110.json>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
FRAMES = ((44, "HAT", (0, 20, 29)), (0, "PCET", (0, 20, 440)))


def xyz_frames(path, steps):
    """Symbols and positions (Å) of the requested steps of an extended-XYZ trajectory (`step=` in the comment)."""
    lines, out, i = Path(path).read_text().splitlines(), {}, 0
    while i < len(lines):
        n = int(lines[i])
        step = int(re.search(r"step=(\d+)", lines[i + 1]).group(1))
        if step in steps:
            rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
            out[step] = ([r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]))
        i += n + 2
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="directory with traj_<id>/ (trajectory.xyz, md.jsonl)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--exchange-checkpoint", type=Path, required=True)
    p.add_argument("--k0-tables", type=Path, required=True)
    p.add_argument("--rvv10-kernel", type=Path, required=True)
    p.add_argument("--architecture-config", type=Path, required=True)
    p.add_argument("--cell-angstrom", type=float, default=12.42)
    a = p.parse_args()
    from scripts.pbeh40_fast_md import electron_analysis
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    from scripts.periodic_point_exchange import point_tables
    a.output.mkdir(parents=True, exist_ok=True)
    model = None
    for tid, mech, steps in FRAMES:
        run = a.runs / f"traj_{tid}"
        logged = {r["step"]: r for r in map(json.loads, (run / "md.jsonl").read_text().splitlines()) if r}
        frames = xyz_frames(run / "trajectory.xyz", set(steps))
        for step in steps:
            symbols, pos = frames[step]
            numbers = np.array([8 if s == "O" else 1 for s in symbols])
            lat = np.eye(3) * a.cell_angstrom
            frac = pos @ np.linalg.inv(lat)
            pos = (frac - np.floor(frac)) @ lat
            rec = dict(atomic_numbers=numbers, positions_angstrom=pos, cell_angstrom=lat, cell_bohr=lat / BOHR_ANG,
                       basis_id=np.asarray("gth-dzvp"))
            if model is None:          # one model for all frames (same cell and atoms); prepare() per geometry
                model = FastPBEh40ROKS(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables,
                                       rvv10_kernel=a.rvv10_kernel, mesh=161, width=0.25, pair_cutoff=8.0,
                                       architecture_config=a.architecture_config, work_dir=a.output / "build",
                                       exchange_checkpoint=a.exchange_checkpoint, exchange_rule=[8, 4, 50],
                                       vdw_mesh=None, ao_thresholds=(1e-5, 1e-5, 1e-8), mesh_cache_gb="auto",
                                       xc_cache_gb=6.0, exchange_backend="ao", ao_exchange=dict(backward="auto"),
                                       k0_kernel="fused", mesh_kernels="auto")
                model.rvv10_carry = 0
            x = pos / BOHR_ANG
            xt = torch.as_tensor(x, dtype=torch.float64, device=model.dev)
            model.prepare(xt)
            s0 = model.scf(model.cold_orbitals(), tol_grad=1e-5, max_cycle=60)
            res = model.roks(s0["mo_coeff"], tol=1e-4)
            ea = electron_analysis(model, res["c"], x, numbers)
            nc = model.nocc - 1
            g, m = model.g, model.mesh
            with torch.no_grad():
                y = point_tables(m.points, g["m_ext"], m.plan, res["c"][:, nc:nc + 2], cache=g["m_cache"]).double()
            dens = (y * y).T.reshape(2, *m.mesh).cpu().numpy()          # [hole, electron], mesh order i, j, k
            ref = logged.get(step, {})
            check = dict(trajectory=tid, mechanism=mech, step=step, time_fs=ref.get("time_fs"),
                         electron_rg_logged=ref.get("electron_rg_angstrom"), electron_rg=ea["electron_rg_angstrom"],
                         centre_logged=ref.get("electron_centre_angstrom"), centre=ea["electron_centre_angstrom"],
                         radical_oxygen_logged=ref.get("radical_oxygen"), radical_oxygen=ea["radical_oxygen"],
                         roks_converged=bool(res.get("converged", True)),
                         norms=[float(d.sum() * m.dv) for d in dens])
            print(json.dumps(check), flush=True)
            np.savez_compressed(a.output / f"he_spin_traj{tid}_step{step}.npz",
                                hole=dens[0].astype(np.float16), electron=dens[1].astype(np.float16),
                                mesh=np.array(m.mesh), cell_angstrom=lat, positions_angstrom=pos, numbers=numbers,
                                check=json.dumps(check))


if __name__ == "__main__":
    main()
