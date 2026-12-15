# Energy conservation of the water model on S₁

Results in the paper: the Methods paragraph on energy conservation (drift of the constant-energy S₁ trajectories of
the hydrated electron, and the drift of the water model, GPU4PySCF and CP2K from four common starting points).

## Part 1: the hydrated-electron trajectories

Input: the trajectories of the water model of `06_hydrated_electron/` (`traj_<id>/md.jsonl`; steps of 0.5 fs). The
drift is the least-squares slope of the conserved energy against time for each trajectory of at least 40 steps.

    python3 scripts/controls_m2_analyze.py --runs <directory that contains esmd/traj_*> --parts c5

Expected: `expected/m2_c5_production.json`; median drift +2.9 mHa/ps per cell of 192 atoms.

## Part 2: four common starting points with every method

`inputs/` holds the conserved-energy series of

- `model/traj_<id>/md.jsonl`: the water model (`scripts.pbeh40_fast_md --state s1`);
- `exact/traj_<id>/md.jsonl`: the reference functional in GPU4PySCF (`scripts.pbeh40_exact_esmd`);
- `cp2k/cp2k_<id>.ener` and `cp2k/cp2kdep_<id>.ener`: CP2K 8.1 at 900 Ry without density smoothing and at the
  deposited settings (`python -m scripts.cp2k_pbeh40_teacher md --s1 ...`).

All start from frame 0 of the deposited trajectories 2, 9, 29 and 32 with the velocities and protocol of
`06_hydrated_electron/`.

    python -m scripts.controls_m2_nve_engines --ids 2 9 29 32 --model inputs/model --exact inputs/exact \
        --cp2k inputs/cp2k --cp2k-deposited inputs/cp2k --output m2_c5_engines.json

Expected: `expected/m2_c5_engines.json`. Over the common window of 60 fs:

| method | median drift (mHa/ps per cell) |
|---|---|
| water model | +1.3 |
| GPU4PySCF, reference functional | −16.1 |
| CP2K, 900 Ry without density smoothing | −14.7 |
| CP2K, deposited settings | −14.6 |
