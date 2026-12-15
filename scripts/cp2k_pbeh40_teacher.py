#!/usr/bin/env python3
"""Teacher (exact PBEh(40)-rVV10) equilibrium-water dynamics with CP2K, for the g(r) / IR / Raman comparison with the
fast runtime (scripts/pbeh40_fast_md.py + scripts/water_spectra.py).

The functional and basis follow the deposited ground-state template of Diaz Miron et al. (Zenodo 03_inputsFiles/
template_gs.inp: PBEh(40)-rVV10, DZVP-GTH, UZH GTH-PBE0, truncated-Coulomb HFX 6 A, EPS_SCHWARZ 1e-6, OT-DIIS
EPS_SCF 1e-6, ASPC); ``--grid`` selects the real-space grid treatment, because CP2K's NN10 smoothing on the 400 Ry
grid moves the forces by 28 meV/A RMS from the grid-converged labels the model was trained on:
  deposited : XC_SMOOTH_RHO NN10, XC_DERIV SPLINE2_SMOOTH, CUTOFF 400 Ry (the published setting)
  plain400  : no smoothing (XC_DERIV PW), 400 Ry
  plain<N>  : no smoothing, CUTOFF N Ry (REL_CUTOFF 60)

Modes
  sp      : ENERGY_FORCE single points at a training record's geometry, one directory per --grid (compare with
            scripts/compare_cp2k_pbeh40_record.py)
  md      : NVT (CSVR) MD from the deposited SI frames x0, x1 of --trajectory (velocities from their difference) or
            from a CP2K restart file; positions / velocities every --traj-every steps, the Berry-phase cell dipole
            (&MOMENTS PERIODIC) every --dipole-every steps
  polar   : snapshot inputs for the analytic (LINRES, Berry phase) polarizability every --stride frames of an MD
            position trajectory, in blocks run sequentially (each snapshot restarts the SCF from the previous one's
            wavefunction): <out>/block_<k>/snap_<frame>/input.inp
  collect : MD energies / temperature, dipoles and snapshot polarizabilities -> one npz for scripts/water_spectra.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BOX = 12.42
BOHR_ANG = 0.529177210903
ANG_FS_TO_AU = (1.0 / BOHR_ANG) * 0.024188843265857   # A/fs -> bohr / atomic time unit
DEBYE_AU = 0.393430307
EV_ANG_AMU_TO_ANG_FS2 = 9.64853321e-3                   # (eV/A)/amu -> A/fs^2
MASS_ASE = {1: 1.008, 8: 15.999}

HEAD = """&GLOBAL
  PROJECT {project}
  RUN_TYPE {run_type}
  PRINT_LEVEL LOW{walltime}
&END GLOBAL
"""

THERMOSTAT = """    TEMPERATURE {temperature}
    &THERMOSTAT
      REGION GLOBAL
      TYPE CSVR
      &CSVR
        TIMECON {timecon}
      &END CSVR
    &END THERMOSTAT"""

MOTION = """&MOTION
  &MD
    ENSEMBLE {ensemble}
    STEPS {steps}
    TIMESTEP 0.5
{thermostat}
  &END MD
  &PRINT
    &TRAJECTORY
      FORMAT XYZ
      &EACH
        MD {traj_every}
      &END EACH
    &END TRAJECTORY
    &VELOCITIES
      FORMAT XYZ
      &EACH
        MD {traj_every}
      &END EACH
    &END VELOCITIES
    &RESTART
      BACKUP_COPIES 2
      &EACH
        MD 20
      &END EACH
    &END RESTART
    &RESTART_HISTORY OFF
    &END RESTART_HISTORY
  &END PRINT
&END MOTION
"""

FORCE_EVAL = """&FORCE_EVAL
  METHOD QS
{properties}
  &DFT
    BASIS_SET_FILE_NAME HFX_BASIS
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME {potential_file}
{wfn_restart}
    CHARGE 0
{spin}
    &SCF
      EPS_SCF 1.0E-6
      SCF_GUESS {guess}
      MAX_SCF 200
      &OT ON
        MINIMIZER DIIS
        ROTATION {rotation}
      &END OT
      &OUTER_SCF T
        TYPE NONE
        EPS_SCF 1.0E-6
        MAX_SCF 200
      &END OUTER_SCF
    &END SCF
    &QS
      EPS_DEFAULT 1.0E-12
      EPS_PGF_ORB 1.0E-14
      EXTRAPOLATION ASPC
    &END QS
    &MGRID
      NGRIDS 5
      CUTOFF {cutoff}
      REL_CUTOFF {rel_cutoff}
    &END MGRID
    &XC
      &XC_GRID
{xc_grid}
      &END XC_GRID
      &XC_FUNCTIONAL
        &PBE T
          SCALE_X 0.60
          SCALE_C 1.00
        &END PBE
      &END XC_FUNCTIONAL
      &HF
        FRACTION 0.40
        &SCREENING
          EPS_SCHWARZ {eps_schwarz}
          SCREEN_ON_INITIAL_P {screen_initial}
        &END SCREENING
        &INTERACTION_POTENTIAL
          POTENTIAL_TYPE TRUNCATED
          CUTOFF_RADIUS 6.00
          T_C_G_DATA t_c_g.dat
        &END INTERACTION_POTENTIAL
        &MEMORY
          EPS_STORAGE_SCALING 0.1
          MAX_MEMORY {max_memory}
        &END MEMORY
      &END HF
      &VDW_POTENTIAL
        POTENTIAL_TYPE NON_LOCAL
        &NON_LOCAL
          TYPE RVV10
          KERNEL_FILE_NAME rVV10_kernel_table.dat
          PARAMETERS 5.30E+000 9.30E-003
        &END NON_LOCAL
      &END VDW_POTENTIAL
    &END XC
{dft_print}
  &END DFT
  &SUBSYS
    &CELL
      ABC {box} {box} {box}
    &END CELL
    &COORD
{coord}
    &END COORD
{velocity}
    &KIND H
      BASIS_SET DZVP-GTH
      POTENTIAL GTH-PBE0-q1{mass_h}
    &END KIND
    &KIND O
      BASIS_SET DZVP-GTH
      POTENTIAL GTH-PBE0-q6{mass_o}
    &END KIND
  &END SUBSYS
{force_print}
&END FORCE_EVAL
"""

MOMENTS = """  &PRINT
    &MOMENTS
      PERIODIC T
      FILENAME =dipole.dat
      COMMON_ITERATION_LEVELS 1
      &EACH
        MD {every}
      &END EACH
    &END MOMENTS
  &END PRINT"""

POLAR = """  &PROPERTIES
    &LINRES
      EPS {eps}
      MAX_ITER 200
      PRECONDITIONER FULL_ALL
      &POLAR
        DO_RAMAN T
        PERIODIC_DIPOLE_OPERATOR T
        &PRINT
          &POLAR_MATRIX
            FILENAME =polar.dat
          &END POLAR_MATRIX
        &END PRINT
      &END POLAR
    &END LINRES
  &END PROPERTIES"""

ROKS = """    ROKS
    MULTIPLICITY 3
    &LOW_SPIN_ROKS
      ENERGY_SCALING 2.0 -2.0
      SPIN_CONFIGURATION 1 2
      SPIN_CONFIGURATION 1 1
    &END LOW_SPIN_ROKS"""

FORCES = """  &PRINT
    &FORCES
      FILENAME =forces.dat
    &END FORCES
  &END PRINT"""


def grid_settings(grid):
    if grid == "deposited":
        return 400.0, 30.0, "        XC_SMOOTH_RHO NN10\n        XC_DERIV SPLINE2_SMOOTH"
    m = re.fullmatch(r"plain(\d+)", grid)
    if not m:
        raise ValueError(f"--grid {grid}: deposited | plain<cutoff Ry>")
    cutoff = float(m.group(1))
    return cutoff, 30.0 if cutoff <= 400 else 60.0, "        XC_SMOOTH_RHO NONE\n        XC_DERIV PW"


def symbols(numbers):
    return ["O" if int(n) == 8 else "H" for n in numbers]


def coord_block(numbers, positions):
    return "\n".join(f"      {s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(symbols(numbers), positions))


def velocity_block(velocities_au):
    rows = "\n".join(f"      {q[0]:.12e} {q[1]:.12e} {q[2]:.12e}" for q in velocities_au)
    return f"    &VELOCITY\n{rows}\n    &END VELOCITY"


def force_eval(numbers, positions, *, grid, potential_file, max_memory, guess="ATOMIC", rotation="T", properties="",
               dft_print="", force_print="", velocities_au=None, wfn=None, eps_schwarz=1e-6, screen_initial=None,
               s1=False, ase_masses=False):
    """``screen_initial``: SCREEN_ON_INITIAL_P (deposited: T, valid with a restart density; default T unless the
    guess is ATOMIC)."""
    cutoff, rel, xc_grid = grid_settings(grid)
    if screen_initial is None:
        screen_initial = guess != "ATOMIC"
    return FORCE_EVAL.format(properties=properties, potential_file=potential_file, guess=guess, rotation=rotation,
                             eps_schwarz=f"{eps_schwarz:.1E}", screen_initial="T" if screen_initial else "F",
                             spin=ROKS if s1 else "    MULTIPLICITY 1",
                             mass_h="\n      MASS 1.008" if ase_masses else "",
                             mass_o="\n      MASS 15.999" if ase_masses else "",
                             cutoff=cutoff, rel_cutoff=rel, xc_grid=xc_grid, max_memory=max_memory,
                             dft_print=dft_print, force_print=force_print, box=BOX,
                             coord=coord_block(numbers, positions),
                             velocity="" if velocities_au is None else velocity_block(velocities_au),
                             wfn_restart="" if wfn is None else f"    WFN_RESTART_FILE_NAME {wfn}")


def write_sp(record, out, grids, potential_file, max_memory, eps_schwarz=1e-6, screen_initial=None, tag=""):
    z = np.load(record)
    numbers, pos = np.asarray(z["atomic_numbers"]), np.asarray(z["positions_angstrom"])
    for grid in grids:
        d = Path(out) / f"{grid}{tag}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "input.inp").write_text(HEAD.format(project=f"sp_{grid}", run_type="ENERGY_FORCE", walltime="") + force_eval(
            numbers, pos, grid=grid, potential_file=potential_file, max_memory=max_memory, force_print=FORCES,
            eps_schwarz=eps_schwarz, screen_initial=screen_initial))
        print(json.dumps(dict(written=str(d), grid=grid, eps_schwarz=eps_schwarz, screen_initial=screen_initial)))


def write_md(si_npz, trajectory, out, *, grid, steps, temperature, timecon, traj_every, dipole_every, potential_file,
             max_memory, restart=None, restart_thermostat=False, wfn=None, walltime_s=None, s1=False,
             v0_forces=None):
    """MD input; ``restart``: CP2K restart file (positions, velocities, step counter; thermostat state only with
    ``restart_thermostat``), ``wfn``: its wavefunction.  SCREEN_ON_INITIAL_P is on only with ``wfn``: from an
    atomic guess it moves the W64 forces by up to 66 meV/A (off: CP2K = the training labels to 2.5 meV/A); from the
    run's own restart density it changes them by 0.03 meV/A RMS (0.06 mHa) and makes HFX 3.3x faster.  ``s1``: LOW_SPIN_ROKS
    S1 (as the deposited ESMD), NVE, ASE masses; positions every step.  ``v0_forces`` (eV/A at frame 0, e.g. the fast
    model's first ESMD frame): v0 = (x1 - x0) / dt - F0 dt / 2m, the start of scripts/pbeh40_fast_md.py and
    scripts/pbeh40_exact_esmd.py; without it v0 = (x1 - x0) / dt."""
    z = np.load(si_npz)
    k = int(np.nonzero(z["ids"] == trajectory)[0][0])
    numbers, x0, x1 = z["numbers"], z["x0"][k], z["x1"][k]
    d = x1 - x0
    d -= BOX * np.round(d / BOX)
    v = d / 0.5
    if v0_forces is not None:
        masses = np.array([MASS_ASE[int(q)] for q in numbers])[:, None]
        v = v - 0.5 * 0.5 * np.asarray(v0_forces) / masses * EV_ANG_AMU_TO_ANG_FS2
    v = v * ANG_FS_TO_AU
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = HEAD.format(project="md", run_type="MD",
                       walltime="" if walltime_s is None else f"\n  WALLTIME {int(walltime_s)}")
    if restart is not None:
        text += (f"&EXT_RESTART\n  RESTART_FILE_NAME {restart}\n  RESTART_THERMOSTAT {'T' if restart_thermostat else 'F'}"
                 f"\n  RESTART_DEFAULT T\n&END EXT_RESTART\n")
    text += MOTION.format(steps=steps, ensemble="NVE" if s1 else "NVT", traj_every=1 if s1 else traj_every,
                          thermostat="" if s1 else THERMOSTAT.format(temperature=temperature, timecon=timecon))
    text += force_eval(numbers, x0, grid=grid, potential_file=potential_file, max_memory=max_memory,
                       dft_print="" if s1 else MOMENTS.format(every=dipole_every), velocities_au=v,
                       guess="ATOMIC" if wfn is None else "RESTART", wfn=wfn, screen_initial=wfn is not None, s1=s1,
                       ase_masses=s1)
    (out / "input.inp").write_text(text)
    print(json.dumps(dict(written=str(out), trajectory=trajectory, grid=grid, steps=steps, temperature=temperature,
                          timecon_fs=timecon, restart=restart)))


def xyz_forces(path):
    """Forces (eV/A) of the first frame of an extended-xyz trajectory (species, pos[3], forces[3] per line)."""
    with open(path) as f:
        n = int(f.readline())
        f.readline()
        return np.array([[float(t) for t in f.readline().split()[4:7]] for _ in range(n)])


def last_md_step(seg):
    e = Path(seg) / "md-1.ener"
    if not e.exists():
        return -1
    rows = [l.split() for l in e.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return int(rows[-1][0]) if rows else -1


def next_segment(root, si_npz, trajectory, *, grid, eq_steps, total_steps, temperature, eq_timecon, prod_timecon,
                 traj_every, dipole_every, potential_file, max_memory, walltime_s):
    """Next restart segment of a long run: <root>/seg_<k>; equilibration (eq_timecon) until eq_steps, production
    (prod_timecon, thermostat state restarted from the second production segment on) until total_steps.  Prints the
    directory to run, or "done"."""
    root = Path(root)
    segs = sorted(root.glob("seg_*"), key=lambda p: int(p.name.split("_")[1]))
    prev = next((s for s in reversed(segs) if (s / "md-1.restart").exists()), None)
    step = last_md_step(prev) if prev is not None else 0
    if step >= total_steps:
        print("done")
        return
    phase = "eq" if step < eq_steps else "prod"
    k = int(segs[-1].name.split("_")[1]) + 1 if segs else 0
    out = root / f"seg_{k:03d}"
    if prev is None:
        restart, wfn, restart_thermostat = None, None, False
    else:
        restart, wfn = str((prev / "md-1.restart").resolve()), str((prev / "md-RESTART.wfn").resolve())
        prev_phase = (prev / "phase").read_text().strip() if (prev / "phase").exists() else "eq"
        restart_thermostat = phase == prev_phase
    write_md(si_npz, trajectory, out, grid=grid, steps=eq_steps if phase == "eq" else total_steps,
             temperature=temperature, timecon=eq_timecon if phase == "eq" else prod_timecon, traj_every=traj_every,
             dipole_every=dipole_every, potential_file=potential_file, max_memory=max_memory, restart=restart,
             restart_thermostat=restart_thermostat, wfn=wfn, walltime_s=walltime_s)
    (out / "phase").write_text(phase)
    print(out)


def read_xyz_frames(path):
    """CP2K XYZ trajectory -> list of (step, positions [N, 3] A)."""
    lines = Path(path).read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        n = int(lines[i].split()[0])
        m = re.search(r"i\s*=\s*(\d+)", lines[i + 1])
        out.append((int(m.group(1)) if m else len(out),
                    np.array([[float(v) for v in l.split()[1:4]] for l in lines[i + 2:i + 2 + n]])))
        i += 2 + n
    return out


def write_polar(md_dir, out, *, stride, start_step, block, grid, potential_file, max_memory, eps, numbers_from):
    frames = [(s, p) for s, p in read_xyz_frames(Path(md_dir) / "md-pos-1.xyz") if s >= start_step]
    frames = [f for f in frames if (f[0] - start_step) % stride == 0]
    numbers = np.load(numbers_from)["numbers"]
    out = Path(out)
    blocks = [frames[i:i + block] for i in range(0, len(frames), block)]
    for b, chunk in enumerate(blocks):
        prev = None
        for step, pos in chunk:
            d = out / f"block_{b:04d}" / f"snap_{step:07d}"
            d.mkdir(parents=True, exist_ok=True)
            guess = "ATOMIC" if prev is None else "RESTART"
            wfn = None if prev is None else f"../snap_{prev:07d}/snap-RESTART.wfn"
            (d / "input.inp").write_text(HEAD.format(project="snap", run_type="ENERGY", walltime="") + force_eval(
                numbers, pos, grid=grid, potential_file=potential_file, max_memory=max_memory, guess=guess,
                rotation="F", properties=POLAR.format(eps=eps), wfn=wfn))
            prev = step
    print(json.dumps(dict(written=str(out), snapshots=len(frames), blocks=len(blocks), stride=stride,
                          first=frames[0][0] if frames else None, last=frames[-1][0] if frames else None)))


def parse_polar(path):
    """3x3 polarizability (bohr^3) from a CP2K LINRES POLAR output."""
    text = Path(path).read_text(errors="replace")
    num = r"\s+([-0-9.Ee+]+)\s+([-0-9.Ee+]+)\s+([-0-9.Ee+]+)"
    # CP2K 8.1: "Polarizability tensor [a.u.]" then rows xx,yy,zz / xy,xz,yz / yx,zx,zy (an [ang^3] copy follows)
    blocks = re.findall(r"POLAR\| Polarizability tensor \[a\.u\.\]\s*\n\s*POLAR\| xx,yy,zz" + num +
                        r"\s*\n\s*POLAR\| xy,xz,yz" + num + r"\s*\n\s*POLAR\| yx,zx,zy" + num, text)
    if blocks:
        xx, yy, zz, xy, xz, yz, yx, zx, zy = (float(v) for v in blocks[-1])
        return np.array([[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]])
    m = re.findall(r"POLAR\|\s+([xyz])" + num, text)        # row-per-axis layout
    if len(m) < 3:
        return None
    return np.array([[float(v) for v in row[1:]] for row in m[-3:]])


def parse_dipoles(path):
    """CP2K MOMENTS file (PERIODIC T, appended each printed MD step): total cell dipoles [Debye], in order [n, 3]."""
    rows = re.findall(r"X=\s*([-0-9.Ee+]+)\s+Y=\s*([-0-9.Ee+]+)\s+Z=\s*([-0-9.Ee+]+)\s+Total=",
                      Path(path).read_text(errors="replace"))
    return np.array([[float(v) for v in r] for r in rows])


def collect(md_dirs, polar_dir, out, numbers_from):
    """MD energies/temperature (md-1.ener), positions, Berry dipoles (dipole.dat, one per printed MD step, aligned
    to the .ener steps), snapshot polarizabilities -> npz."""
    ener, frames, dsteps, dips = [], [], [], []
    for d in md_dirs:
        e = np.loadtxt(Path(d) / "md-1.ener", ndmin=2)
        ener.append(e)
        frames += read_xyz_frames(Path(d) / "md-pos-1.xyz")
        if (Path(d) / "dipole.dat").exists():
            dp = parse_dipoles(Path(d) / "dipole.dat")
            n = min(len(dp), len(e))
            if len(dp) != len(e):
                print(json.dumps(dict(warning="dipoles vs ener rows", dir=str(d), dipoles=len(dp), ener=len(e))))
            dsteps.append(e[-n:, 0].astype(int)); dips.append(dp[-n:] * DEBYE_AU)
    ener = np.concatenate(ener)
    _, keep = np.unique(ener[:, 0], return_index=True)
    ener = ener[keep]
    if dsteps:
        ds, dp = np.concatenate(dsteps), np.concatenate(dips)
        _, k = np.unique(ds[::-1], return_index=True)
        k = np.sort(len(ds) - 1 - k)
        dsteps, dips = ds[k], dp[k]
    else:
        dsteps, dips = np.zeros(0, int), np.zeros((0, 3))
    pol_steps, pol = [], []
    if polar_dir is not None:
        for f in sorted(Path(polar_dir).glob("block_*/snap_*/output.log")):
            a = parse_polar(f)
            if a is not None:
                pol_steps.append(int(f.parent.name.split("_")[1]))
                pol.append(a)
    steps = np.array([s for s, _ in frames])
    _, keep = np.unique(steps, return_index=True)
    np.savez(out, ener=ener, frame_steps=steps[keep], positions=np.array([frames[i][1] for i in keep]),
             polar_steps=np.array(pol_steps), polarizability=np.array(pol), dipole_steps=dsteps, dipole_au=dips,
             numbers=np.load(numbers_from)["numbers"])
    print(json.dumps(dict(out=str(out), md_steps=len(ener), frames=len(keep), polarizabilities=len(pol),
                          dipoles=len(dips))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("sp", "md", "polar"):
        q = sub.add_parser(name)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--potential-file", default="GTH_PBE0_UZH_H_O")
        q.add_argument("--max-memory", type=int, default=8000, help="HFX in-core storage per MPI rank (MiB)")
        if name == "sp":
            q.add_argument("--record", type=Path, required=True)
            q.add_argument("--grids", nargs="+", default=["deposited", "plain400", "plain900"])
            q.add_argument("--eps-schwarz", type=float, default=1e-6)
            q.add_argument("--screen-initial", choices=["auto", "T", "F"], default="auto")
            q.add_argument("--tag", default="")
        else:
            q.add_argument("--grid", default="deposited")
    q = sub.choices["md"]
    q.add_argument("--si-npz", type=Path, required=True)
    q.add_argument("--trajectory", type=int, default=0)
    q.add_argument("--steps", type=int, default=4000)
    q.add_argument("--temperature", type=float, default=300.0)
    q.add_argument("--timecon", type=float, default=100.0, help="CSVR time constant (fs)")
    q.add_argument("--traj-every", type=int, default=2)
    q.add_argument("--dipole-every", type=int, default=1)
    q.add_argument("--restart", default=None, help="CP2K restart file (EXT_RESTART; positions, velocities, step)")
    q.add_argument("--s1", action="store_true", help="LOW_SPIN_ROKS S1 NVE (ESMD), ASE masses")
    q.add_argument("--v0-forces", type=Path, default=None,
                   help="extended xyz whose first frame's forces (eV/A) give the half-kick v0 correction")
    q = sub.add_parser("segment", help="next restart segment of a long MD run (prints its directory or 'done')")
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--si-npz", type=Path, required=True)
    q.add_argument("--trajectory", type=int, default=0)
    q.add_argument("--grid", default="plain900")
    q.add_argument("--eq-steps", type=int, default=4000)
    q.add_argument("--total-steps", type=int, default=24000)
    q.add_argument("--temperature", type=float, default=300.0)
    q.add_argument("--eq-timecon", type=float, default=100.0)
    q.add_argument("--prod-timecon", type=float, default=1000.0)
    q.add_argument("--traj-every", type=int, default=2)
    q.add_argument("--dipole-every", type=int, default=1)
    q.add_argument("--potential-file", default="GTH_PBE0_UZH_H_O")
    q.add_argument("--max-memory", type=int, default=2500)
    q.add_argument("--walltime-s", type=float, default=None)
    q = sub.choices["polar"]
    q.add_argument("--md-dir", type=Path, required=True)
    q.add_argument("--si-npz", type=Path, required=True, help="atomic numbers")
    q.add_argument("--stride", type=int, default=6, help="MD steps between snapshots (positions printed every 2)")
    q.add_argument("--start-step", type=int, default=0)
    q.add_argument("--block", type=int, default=100)
    q.add_argument("--eps", type=float, default=1e-5)
    q = sub.add_parser("collect")
    q.add_argument("--md-dirs", type=Path, nargs="+", required=True)
    q.add_argument("--polar-dir", type=Path, default=None)
    q.add_argument("--si-npz", type=Path, required=True, help="atomic numbers")
    q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "sp":
        write_sp(a.record, a.out, a.grids, a.potential_file, a.max_memory, a.eps_schwarz,
                 None if a.screen_initial == "auto" else a.screen_initial == "T", a.tag)
    elif a.mode == "md":
        write_md(a.si_npz, a.trajectory, a.out, grid=a.grid, steps=a.steps, temperature=a.temperature,
                 timecon=a.timecon, traj_every=a.traj_every, dipole_every=a.dipole_every,
                 potential_file=a.potential_file, max_memory=a.max_memory, restart=a.restart, s1=a.s1,
                 v0_forces=None if a.v0_forces is None else xyz_forces(a.v0_forces))
    elif a.mode == "polar":
        write_polar(a.md_dir, a.out, stride=a.stride, start_step=a.start_step, block=a.block, grid=a.grid,
                    potential_file=a.potential_file, max_memory=a.max_memory, eps=a.eps, numbers_from=a.si_npz)
    elif a.mode == "segment":
        next_segment(a.root, a.si_npz, a.trajectory, grid=a.grid, eq_steps=a.eq_steps, total_steps=a.total_steps,
                     temperature=a.temperature, eq_timecon=a.eq_timecon, prod_timecon=a.prod_timecon,
                     traj_every=a.traj_every, dipole_every=a.dipole_every, potential_file=a.potential_file,
                     max_memory=a.max_memory, walltime_s=a.walltime_s)
    else:
        collect(a.md_dirs, a.polar_dir, a.out, a.si_npz)


if __name__ == "__main__":
    main()
