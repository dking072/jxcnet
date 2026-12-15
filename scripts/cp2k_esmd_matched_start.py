#!/usr/bin/env python3
"""Hydrated-electron settings audit: CP2K S1 dynamics from the model's starting point (x0, v0 and the vertical
HOMO->LUMO S1 state), at the deposited grid settings and at the label settings, to separate the grid settings, the
starting state and the deposited workflow in the model-vs-deposited HAT/PCET differences.

CP2K's LOW_SPIN_ROKS cannot restart from a closed-shell wfn, and from an atomic guess it often finds a different,
lower ROKS solution (0.07-0.13 eV below the model, the exact functional and the deposited runs).  Here S0 is solved
as an open-shell (UKS) singlet by diagonalization with ADDED_MOS, so its restart file holds the LUMO; its occupation
header is rewritten to the triplet's (alpha N/2+1, beta N/2-1; CP2K aborts when the file has more occupied MOs than
ROKS allocates), so ROKS restarted from it occupies the HOMO and the LUMO singly, the start of the model and of
scripts/pbeh40_exact_esmd.py.

Per trajectory and grid, three stages in <out>/traj_<k>/<grid>/:
  s0 : UKS singlet S0, diagonalization, ADDED_MOS 4, atomic guess, SCREEN_ON_INITIAL_P F (energy)
  s1 : ROKS S1 from s0's wfn (``roks-wfn``: s1/guess.wfn), SCREEN_ON_INITIAL_P F (energy; vertical = E_s1 - E_s0)
  md : S1 NVE (ASE masses) from s1's wfn, SCREEN_ON_INITIAL_P T (safe from the run's own density), v0 from the
       model's frame-0 forces (cp2k_pbeh40_teacher.write_md)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from pathlib import Path

import numpy as np

from scripts.cp2k_pbeh40_teacher import HEAD, force_eval, write_md, xyz_forces

DIAG_SCF = """      ADDED_MOS 4
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.2
      &END MIXING"""


def s0_open_shell(text):
    """UKS singlet by diagonalization with four added MOs (the restart file then holds the LUMO)."""
    text = text.replace("    MULTIPLICITY 1", "    UKS\n    MULTIPLICITY 1")
    text, n = re.subn(r"      &OT ON\n.*?      &END OT", DIAG_SCF, text, flags=re.S)
    assert n == 1 and "UKS" in text
    return text


def fortran_records(path):
    data, recs, i = Path(path).read_bytes(), [], 0
    while i < len(data):
        (n,) = struct.unpack("<i", data[i:i + 4])
        recs.append(data[i + 4:i + 4 + n])
        assert struct.unpack("<i", data[i + 4 + n:i + 8 + n])[0] == n
        i += n + 8
    return recs


def roks_wfn(src, dst):
    """Rewrite a closed-shell UKS restart file (CP2K qs_mo_io: header, nset/nshell/nso info, then per spin
    [nmo homo lfomo nelectron], [eigenvalues occupations], nmo coefficient records) to the triplet occupation:
    alpha N/2+1 (the LUMO singly occupied), beta N/2-1 (the HOMO emptied).  Coefficients are unchanged."""
    recs = fortran_records(src)
    natom, nspin, nao = struct.unpack("<5i", recs[0])[:3]
    assert nspin == 2, "needs an open-shell (UKS) restart file"
    i, out, nel = 4, recs[:4], None
    for spin, delta in ((0, +1), (1, -1)):
        nmo, homo, lfomo, ne = struct.unpack("<4i", recs[i])
        assert homo == ne and nmo > homo, (nmo, homo, ne)
        nel = ne + delta
        occ = np.zeros(nmo)
        occ[:nel] = 1.0
        eig = np.frombuffer(recs[i + 1], dtype="<f8")[:nmo]
        out += [struct.pack("<4i", nmo, nel, nel + 1, nel), eig.tobytes() + occ.tobytes()] + recs[i + 2:i + 2 + nmo]
        i += 2 + nmo
    assert i == len(recs)
    Path(dst).write_bytes(b"".join(struct.pack("<i", len(r)) + r + struct.pack("<i", len(r)) for r in out))
    print(json.dumps(dict(roks_wfn=str(dst), nao=nao, alpha=nel + 2, beta=nel)))


def write(si_npz, trajectory, out, grid, *, v0_xyz, steps, potential_file, max_memory):
    z = np.load(si_npz)
    k = int(np.nonzero(z["ids"] == trajectory)[0][0])
    numbers, x0 = z["numbers"], z["x0"][k]
    root = Path(out) / f"traj_{trajectory}" / grid
    for stage in ("s0", "s1"):
        (root / stage).mkdir(parents=True, exist_ok=True)
    common = dict(grid=grid, potential_file=Path(potential_file).name, max_memory=max_memory)
    (root / "s0" / "input.inp").write_text(
        HEAD.format(project="s0", run_type="ENERGY", walltime="")
        + s0_open_shell(force_eval(numbers, x0, guess="ATOMIC", screen_initial=False, **common)))
    (root / "s1" / "input.inp").write_text(
        HEAD.format(project="s1", run_type="ENERGY", walltime="")
        + force_eval(numbers, x0, guess="RESTART", wfn="guess.wfn", screen_initial=False, s1=True,
                     ase_masses=True, **common))
    write_md(si_npz, trajectory, root / "md", grid=grid, steps=steps, temperature=300.0, timecon=100.0,
             traj_every=1, dipole_every=1, potential_file=Path(potential_file).name, max_memory=max_memory,
             wfn="../s1/s1-RESTART.wfn", s1=True, v0_forces=xyz_forces(v0_xyz))
    for stage in ("s0", "s1", "md"):
        shutil.copy(potential_file, root / stage / Path(potential_file).name)
    print(json.dumps(dict(written=str(root), trajectory=trajectory, grid=grid, steps=steps, v0_from=str(v0_xyz))))


def total_energy(path):
    hits = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[a\.u\.\]:\s+(\S+)", Path(path).read_text())
    return float(hits[-1]) if hits else None


def collect(out):
    """Vertical S1 - S0 (eV) per run and the MD energy record (md-1.ener) as json lines."""
    for d in sorted(Path(out).glob("traj_*/*")):
        e0, e1 = (total_energy(d / s / "output.log") if (d / s / "output.log").exists() else None for s in ("s0", "s1"))
        ener = d / "md" / "md-1.ener"
        rows = np.loadtxt(ener, ndmin=2) if ener.exists() and ener.stat().st_size else np.zeros((0, 7))
        print(json.dumps(dict(run=f"{d.parent.name}/{d.name}", e_s0_ha=e0, e_s1_ha=e1,
                              vertical_ev=None if None in (e0, e1) else round((e1 - e0) * 27.211386, 4),
                              md_steps=int(rows[-1, 0]) if len(rows) else 0,
                              drift_mha=None if len(rows) < 2 else round((rows[-1, 5] - rows[0, 5]) * 1e3, 3))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("write")
    q.add_argument("--si-npz", type=Path, required=True)
    q.add_argument("--trajectory", type=int, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--grids", nargs="+", default=["deposited", "plain900"])
    q.add_argument("--v0-xyz", type=Path, required=True, help="the model's ESMD trajectory (frame 0 with forces)")
    q.add_argument("--steps", type=int, default=240)
    q.add_argument("--potential-file", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    q.add_argument("--max-memory", type=int, default=2500, help="HFX in-core storage per MPI rank (MiB)")
    q = sub.add_parser("collect")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("roks-wfn", help="s0's UKS restart file -> the triplet-occupation guess for s1")
    q.add_argument("src", type=Path)
    q.add_argument("dst", type=Path)
    a = p.parse_args()
    if a.mode == "write":
        for grid in a.grids:
            write(a.si_npz, a.trajectory, a.out, grid, v0_xyz=a.v0_xyz, steps=a.steps,
                  potential_file=a.potential_file, max_memory=a.max_memory)
    elif a.mode == "roks-wfn":
        roks_wfn(a.src, a.dst)
    else:
        collect(a.out)


if __name__ == "__main__":
    main()
